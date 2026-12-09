#!/usr/bin/env python3
"""Lift Wan VAE latents onto T4GS Gaussians for one Spring window and render them at every frame.

    python scripts/vae_lifting/render.py \
        --checkpoint /path/to/t4gs.ckpt --features outputs/vae_lifting/best.ckpt \
        --spring-root /path/to/Spring --vae /path/to/Wan2.1_VAE.pth \
        --scene 0014 --output outputs/vae_lifting/render

The window is the 15 frames from --start (default: the first window of the scene whose context
baseline is in the range used for training). The latents of its 8 context frames (every other frame)
are encoded with the Wan VAE, lifted onto the Gaussians and rendered from the camera of each of the
15 frames. Outputs in <output>/<window id>/:

    latent/<frame>.npy    rendered latent, float16 (16, 60, 60)
    metrics.json          latent MSE against the teacher latent of each frame
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from common import (
    atomic_json,
    build_encoder,
    encode_frames,
    enumerate_windows,
    frame_path,
    load_config,
    load_spring,
    load_vae,
    make_batch,
    make_window,
    read_vae_input,
    render_feature,
)
from src.model.vae_feature_lifting import VAEFeatureLifter


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="T4GS checkpoint (t4gs.ckpt)")
    parser.add_argument("--features", type=Path, required=True, help="Feature weights written by train.py (best.ckpt)")
    parser.add_argument("--spring-root", type=Path, required=True, help="Spring root (the folder that contains train/)")
    parser.add_argument("--vae", type=Path, required=True, help="Wan2.1_VAE.pth")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--start", type=int, help="Zero-based index of the first frame of the window")
    parser.add_argument("--output", type=Path, default=Path("outputs/vae_lifting/render"))
    args = parser.parse_args()
    torch.set_num_threads(4)

    weights = torch.load(str(args.features), map_location="cpu")

    cfg = load_config()
    ds = load_spring(cfg, args.spring_root)
    if args.scene not in ds.scenes:
        raise ValueError(f"Unknown scene {args.scene}; available: {sorted(ds.scenes)}")
    # Windows whose context baseline passes the dataset's baseline filter, as in training.
    starts = [w["start"] for w in enumerate_windows(ds, stride=1) if w["scene"] == args.scene]
    if not starts:
        raise ValueError(f"Scene {args.scene} has no window with a context baseline in the range used for training")
    start = starts[0] if args.start is None else args.start
    if start not in starts:
        raise ValueError(f"--start {start} is not a valid window of scene {args.scene}; choose one of {starts}")
    window = make_window(args.scene, start)

    encoder = build_encoder(cfg, args.checkpoint)
    lifter = VAEFeatureLifter(encoder).cuda()
    lifter.decoder.load_feature_state_dict(weights["features"])
    vae = load_vae(args.vae)

    batch = make_batch(ds, window, encoder)
    view = batch["target"]
    frames = view["index"][0].tolist()
    inputs = torch.stack([read_vae_input(frame_path(ds, args.scene, i)) for i in frames])
    teacher = encode_frames(vae, inputs)
    # The context frames are the even offsets of the window.
    gaussians, features = lifter(batch["context"], teacher[None, ::2], view["index"][0])

    rendered = torch.cat([render_feature(gaussians[t], features[t], view, i) for i, t in enumerate(frames)])
    if not torch.isfinite(rendered).all():
        raise ValueError("Non-finite rendered latent")

    out = args.output / window["sample_id"]
    (out / "latent").mkdir(parents=True, exist_ok=True)
    mse = (rendered - teacher).square().mean(dim=(1, 2, 3)).tolist()
    for i, t in enumerate(frames):
        np.save(out / "latent" / f"{t:05d}.npy", rendered[i].half().cpu().numpy(), allow_pickle=False)

    context_mse = [m for i, m in enumerate(mse) if i % 2 == 0]
    between_mse = [m for i, m in enumerate(mse) if i % 2 == 1]
    metrics = {
        "window": window,
        "feature_checkpoint": str(args.features.resolve()),
        "feature_checkpoint_step": weights["step"],
        "latent_mse_context_frames": sum(context_mse) / len(context_mse),
        "latent_mse_in_between_frames": sum(between_mse) / len(between_mse),
        # MSE of an all-zero prediction on the same frames, for reference.
        "zero_feature_mse": float(teacher.square().mean()),
        "latent_mse_per_frame": dict(zip([f"{t:05d}" for t in frames], mse)),
    }
    atomic_json(out / "metrics.json", metrics)
    print(f"Wrote {out}")
    print(f"latent MSE: context frames {metrics['latent_mse_context_frames']:.4f}, "
          f"in-between frames {metrics['latent_mse_in_between_frames']:.4f} "
          f"(all-zero prediction: {metrics['zero_feature_mse']:.4f})")


if __name__ == "__main__":
    main()
