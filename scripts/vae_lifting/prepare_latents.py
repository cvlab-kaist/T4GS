#!/usr/bin/env python3
"""Cache the Wan VAE teacher latents of every Spring frame used by the lifting windows.

    python scripts/vae_lifting/prepare_latents.py \
        --spring-root /path/to/Spring --vae /path/to/Wan2.1_VAE.pth --output /path/to/spring_vae_latents

Writes <output>/<scene>/<frame index>.npy, one float16 array of shape (16, 60, 60) per frame. Frame
indices are zero-based (Spring file names are index + 1). Existing files are kept, so an interrupted
run can be restarted with the same command.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from common import (
    LATENT_SHAPE,
    encode_frames,
    enumerate_windows,
    frame_path,
    latent_path,
    load_config,
    load_spring,
    load_vae,
    read_vae_input,
    save_latent,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spring-root", type=Path, required=True, help="Spring root (the folder that contains train/)")
    parser.add_argument("--vae", type=Path, required=True, help="Wan2.1_VAE.pth")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", nargs="*", help="Only these scenes (default: every training scene)")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(4)

    ds = load_spring(load_config(), args.spring_root)
    plan = enumerate_windows(ds)
    if args.scenes:
        plan = [w for w in plan if w["scene"] in set(args.scenes)]
    if not plan:
        raise ValueError("No windows to prepare")
    keys = sorted({(w["scene"], i) for w in plan for i in range(w["start"], w["end"] + 1)})
    pending = [(s, i) for s, i in keys if not latent_path(args.output, s, i).is_file()]
    print(f"{len(plan)} windows, {len(keys)} frames, {len(pending)} to encode", flush=True)

    vae = load_vae(args.vae)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(pending), args.batch_size):
            items = pending[start:start + args.batch_size]
            images = torch.stack(list(pool.map(read_vae_input, [frame_path(ds, s, i) for s, i in items])))
            latents = encode_frames(vae, images)
            assert latents.shape == (len(items), *LATENT_SHAPE) and torch.isfinite(latents).all()
            for (scene, index), latent in zip(items, latents):
                save_latent(latent_path(args.output, scene, index), latent)
            done = start + len(items)
            if start == 0 or done % 100 < args.batch_size or done == len(pending):
                remaining = (time.monotonic() - started) / done * (len(pending) - done)
                print(f"encoded {done}/{len(pending)} frames, {remaining:.0f}s left", flush=True)

    # Each frame must be encoded independently of the others in its batch.
    scene, index = keys[0]
    alone = encode_frames(vae, read_vae_input(frame_path(ds, scene, index))[None])[0]
    cached = torch.from_numpy(np.load(latent_path(args.output, scene, index))).cuda().float()
    difference = float((alone - cached).abs().max())
    assert difference < 0.08, f"Batched and single-frame encodings differ by {difference}"
    print(f"Teacher latents complete: {args.output} (single-frame check: max abs diff {difference:.4f})", flush=True)


if __name__ == "__main__":
    main()
