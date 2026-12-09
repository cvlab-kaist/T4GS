"""Shared pieces of the Wan VAE latent lifting example on Spring.

Data contract:
  - A window is 15 consecutive left-camera frames of one Spring training scene. The 8 frames at
    offsets 0, 2, ..., 14 are the context frames given to T4GS; all 15 frames are targets.
  - T4GS sees the 224x224 center crop of each context frame. The teacher is the Wan2.1 VAE applied to
    the same crop at 480x480, one frame at a time, which gives a 16x60x60 latent per frame.
  - Cameras follow the T4GS training recipe: poses relative to the first context camera, translation
    divided by the largest context baseline, and the fixed normalized intrinsics below.
  - Rendering uses near = 0.1 and far = 100 in this normalized frame for every window.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from dacite import Config, from_dict
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data._utils.collate import default_collate

from src.dataset.dataset_spring import DatasetSpring, DatasetSpringCfg
from src.dataset.shims.crop_shim import rescale_and_crop
from src.misc.cam_utils import camera_normalization
from src.model.encoder import get_encoder
from src.model.encoder.encoder_vggt import EncoderVGGTCfg

VAE_SOURCE = ROOT / "submodules/DiffSynth-Studio/diffsynth/models/wan_video_vae.py"

NUM_CONTEXT = 8
NUM_TARGET = 2 * NUM_CONTEXT - 1
LATENT_SHAPE = (16, 60, 60)
VAE_IMAGE_SIZE = 480
# Normalized intrinsics the released checkpoint was trained with (force_davis_intrinsics).
INTRINSICS = [[0.8767, 0.0, 0.5], [0.0, 0.8767, 0.5], [0.0, 0.0, 1.0]]
# The 224x224 encoder input is the 1920x1080 frame resized to 398x224 and center-cropped to columns
# 87..311. This is the same region in the original frame.
CROP_BOX = (87 / 398 * 1920, 0, 311 / 398 * 1920, 1080)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def atomic_torch_save(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def to_cuda(value):
    if torch.is_tensor(value):
        return value.cuda()
    if isinstance(value, dict):
        return {k: to_cuda(v) for k, v in value.items()}
    return value


# ---------------------------------------------------------------------------
# Config, model, dataset
# ---------------------------------------------------------------------------

def load_config():
    """config/main.yaml with the T4GS training recipe, i.e. the settings of the released checkpoint."""
    with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
        return compose(config_name="main", overrides=["+training=t4gs"])


def _typed(data_class, node):
    return from_dict(data_class, OmegaConf.to_container(node, resolve=True), config=Config(type_hooks={Path: Path}))


def build_encoder(cfg, checkpoint):
    """T4GS encoder (images -> Gaussians) with the weights of a T4GS checkpoint, in eval mode on the GPU."""
    encoder_cfg = _typed(EncoderVGGTCfg, cfg.model.encoder)
    encoder_cfg.gradient_checkpoint = False
    encoder, _ = get_encoder(encoder_cfg)
    state = torch.load(str(checkpoint), map_location="cpu", mmap=True)["state_dict"]
    encoder.load_state_dict({k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}, strict=True)
    del state
    return encoder.cuda().eval()


def load_spring(cfg, spring_root):
    """Spring training scenes. Only the frame lists and camera poses of the dataset class are used."""
    spring_cfg = _typed(DatasetSpringCfg, cfg.dataset.spring)
    spring_cfg.roots = [Path(spring_root)]
    spring_cfg.augment = False
    spring_cfg.force_davis_intrinsics = True
    # Keep near = 0.1 and far = 100 in the normalized frame. Dividing them by the context baseline
    # pushes the near plane into the scene in windows where the camera barely moves.
    spring_cfg.scale_bounds_with_baseline = False
    sampler = SimpleNamespace(num_context_views=NUM_CONTEXT, cfg=SimpleNamespace(gap=2, initial_gap=2))
    return DatasetSpring(spring_cfg, "train", sampler)


def enumerate_windows(ds, stride=2):
    """All 15-frame windows whose context baseline passes the dataset's baseline filter."""
    span = NUM_TARGET - 1
    plan = []
    for scene in sorted(ds.scenes):
        poses = torch.tensor(np.linalg.inv(np.array([f["extrinsics"] for f in ds.scenes[scene]])), dtype=torch.float32)
        positions = poses[:, :3, 3]
        static = bool((positions - positions[:1]).norm(dim=1).max() < ds.cfg.baseline_min)
        for start in range(0, len(poses) - span, stride):
            context = positions[start:start + NUM_TARGET:2]
            scale = (context[1:] - context[:1]).norm(dim=1).max()
            if (ds.cfg.baseline_min <= scale <= ds.cfg.baseline_max) or (scale < ds.cfg.baseline_min and static):
                plan.append(make_window(scene, start))
    return plan


def make_window(scene, start):
    end = start + NUM_TARGET - 1
    return {"scene": scene, "start": start, "end": end, "sample_id": f"spring_{scene}_left_{start:05d}_{end:05d}_gap2"}


def frame_path(ds, scene, index):
    return Path(ds.scenes[scene][index]["rgb_file_path"])


def read_frame(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != (1920, 1080):
            image = image.resize((1920, 1080), Image.Resampling.BILINEAR)
        return image.copy()


def read_encoder_input(path):
    """224x224 T4GS input in [0, 1]."""
    tensor = torch.from_numpy(np.array(read_frame(path))).permute(2, 0, 1).float() / 255
    return rescale_and_crop(tensor, torch.eye(3), (224, 224))[0]


def read_vae_input(path):
    """480x480 Wan VAE input in [-1, 1], covering the same region as the T4GS input."""
    image = read_frame(path).crop(CROP_BOX).resize((VAE_IMAGE_SIZE, VAE_IMAGE_SIZE), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 127.5 - 1


def make_batch(ds, window, encoder):
    """Context images and context/target cameras of one window, as a batch of size 1 on the GPU."""
    frames = ds.scenes[window["scene"]]
    poses = torch.tensor(np.linalg.inv(np.array([f["extrinsics"] for f in frames])), dtype=torch.float32)
    context = torch.arange(window["start"], window["end"] + 1, 2)
    target = torch.arange(window["start"], window["end"] + 1)
    scale = (poses[context[1:], :3, 3] - poses[context[0], :3, 3]).norm(dim=1).max()
    if scale < ds.cfg.baseline_min:
        # Static camera: the whole scene must be static for the window to be in the plan.
        assert (poses[:, :3, 3] - poses[:1, :3, 3]).norm(dim=1).max() < ds.cfg.baseline_min
        poses = torch.eye(4).repeat(len(poses), 1, 1)
        scale = torch.tensor(1.0)
    else:
        assert scale <= ds.cfg.baseline_max
        poses[:, :3, 3] /= scale
    poses = camera_normalization(poses[context[:1]], poses)
    intrinsics = torch.tensor(INTRINSICS)
    example = {
        name: {
            "extrinsics": poses[index],
            "intrinsics": intrinsics.repeat(len(index), 1, 1),
            "index": index,
            "near": ds.get_scaled_bound("near", len(index), scale),
            "far": ds.get_scaled_bound("far", len(index), scale),
        }
        for name, index in [("context", context), ("target", target)]
    }
    example["context"]["image"] = torch.stack(
        [read_encoder_input(frames[i]["rgb_file_path"]) for i in context.tolist()]
    )
    return encoder.get_data_shim()(to_cuda(default_collate([example])))


# ---------------------------------------------------------------------------
# Wan VAE teacher
# ---------------------------------------------------------------------------

def load_vae(weights):
    """Wan2.1 VAE (Wan2.1_VAE.pth), loaded from the single source file so that no other DiffSynth module is needed."""
    spec = importlib.util.spec_from_file_location("t4gs_wan_video_vae", VAE_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    vae = module.WanVideoVAE()
    state = torch.load(str(weights), map_location="cpu", mmap=True)
    vae.load_state_dict(vae.state_dict_converter().from_civitai(state), strict=True)
    return vae.eval().requires_grad_(False).to(device="cuda", dtype=torch.bfloat16)


@torch.no_grad()
def encode_frames(vae, images):
    """[n, 3, 480, 480] in [-1, 1] -> [n, 16, 60, 60] normalized latent means.

    Every image is encoded as its own one-frame video, so there is no temporal compression and the
    images in a batch do not influence one another.
    """
    x = images.unsqueeze(2).to(device="cuda", dtype=torch.bfloat16)
    return vae.single_encode(x, device="cuda")[:, :, 0].float()


# ---------------------------------------------------------------------------
# Cached teacher latents
# ---------------------------------------------------------------------------

def latent_path(root, scene, index):
    return Path(root) / scene / f"{index:05d}.npy"


def save_latent(path, latent):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, latent.detach().half().cpu().numpy(), allow_pickle=False)
    tmp.replace(path)


def load_latents(root, scene, indices):
    arrays = [np.load(latent_path(root, scene, i), allow_pickle=False) for i in indices]
    if any(a.shape != LATENT_SHAPE or a.dtype != np.float16 or not np.isfinite(a).all() for a in arrays):
        raise ValueError(f"Invalid cached latent in {Path(root) / scene}")
    return torch.from_numpy(np.stack(arrays)).to(device="cuda", dtype=torch.float32)


def has_latents(root, window):
    return all(latent_path(root, window["scene"], i).is_file() for i in range(window["start"], window["end"] + 1))


# ---------------------------------------------------------------------------
# Feature rendering
# ---------------------------------------------------------------------------

def render_feature(gaussians, features, view, i):
    """Render the lifted latent of one timestamp from view i at the latent resolution: [1, 16, 60, 60].

    The Gaussians are detached, so the latent loss trains the features only.
    """
    from src.model.decoder.cuda_splatting_feature import render_feature_cuda

    return render_feature_cuda(
        view["extrinsics"][:, i],
        view["intrinsics"][:, i],
        view["near"][:, i],
        view["far"][:, i],
        LATENT_SHAPE[1:],
        gaussians.means.detach().float(),
        gaussians.covariances.detach().float(),
        gaussians.harmonics.detach().float(),
        gaussians.opacities.detach().float(),
        features.float().contiguous(),
        scale_invariant=True,
        low_pass_filter=0.3,
    )
