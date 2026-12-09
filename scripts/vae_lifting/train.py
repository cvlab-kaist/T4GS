#!/usr/bin/env python3
"""Train the feature stream that lifts Wan VAE latents onto frozen T4GS Gaussians.

    python scripts/vae_lifting/train.py \
        --checkpoint /path/to/t4gs.ckpt --spring-root /path/to/Spring \
        --latents /path/to/spring_vae_latents --run outputs/vae_lifting

T4GS stays frozen; the script checks that its Gaussians are unchanged by the feature stream and that
none of its parameters receive a gradient. Each step takes one window, lifts the latents of the 8
context frames and supervises the latent rendered at one context timestamp and one in-between
timestamp with the teacher latent of that frame (MSE at 60x60).

Outputs in --run: best.ckpt (feature weights with the lowest validation MSE), latest.ckpt (feature
weights, optimizer and RNG state; rerun the same command to resume), metrics.jsonl, validation.jsonl.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    NUM_TARGET,
    atomic_json,
    atomic_torch_save,
    build_encoder,
    enumerate_windows,
    has_latents,
    load_config,
    load_latents,
    load_spring,
    make_batch,
    render_feature,
)
from src.model.vae_feature_lifting import VAEFeatureLifter

SEED = 111123


def predict(lifter, ds, latents_root, window, offsets):
    """Rendered and teacher latents of the target frames at `offsets` of one window: [len(offsets), 16, 60, 60] each."""
    batch = make_batch(ds, window, lifter.encoder)
    context = batch["context"]["index"][0].tolist()
    context_latents = load_latents(latents_root, window["scene"], context)[None]
    timestamps = batch["target"]["index"][0][offsets]
    gaussians, features = lifter(batch["context"], context_latents, timestamps)
    rendered = torch.cat(
        [
            render_feature(gaussians[t], features[t], batch["target"], offset)
            for t, offset in zip(timestamps.tolist(), offsets)
        ],
        dim=0,
    )
    teacher = load_latents(latents_root, window["scene"], timestamps.tolist())
    return rendered, teacher


@torch.no_grad()
def evaluate(lifter, ds, latents_root, windows):
    losses, zeros = [], []
    for window in windows:
        rendered, teacher = predict(lifter, ds, latents_root, window, [0, NUM_TARGET // 2, NUM_TARGET - 1])
        losses.append(float(F.mse_loss(rendered, teacher)))
        zeros.append(float(teacher.square().mean()))
    return {
        "latent_mse": sum(losses) / len(losses),
        # MSE of an all-zero prediction on the same frames, for reference.
        "zero_feature_mse": sum(zeros) / len(zeros),
        "windows": len(windows),
        "frames": len(windows) * 3,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="T4GS checkpoint (t4gs.ckpt)")
    parser.add_argument("--spring-root", type=Path, required=True, help="Spring root (the folder that contains train/)")
    parser.add_argument("--latents", type=Path, required=True, help="Output folder of prepare_latents.py")
    parser.add_argument("--run", type=Path, default=Path("outputs/vae_lifting"))
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--val-scenes", nargs="+", default=["0014", "0038"], help="Scenes held out from training")
    parser.add_argument("--smoke", action="store_true", help="Overfit one window for a quick end-to-end check")
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    ds = load_spring(cfg, args.spring_root)
    plan = [w for w in enumerate_windows(ds) if has_latents(args.latents, w)]
    val_scenes = set(args.val_scenes)
    training = [w for w in plan if w["scene"] not in val_scenes]
    validation = []
    for scene in sorted(val_scenes):
        candidates = [w for w in plan if w["scene"] == scene]
        if not candidates:
            raise ValueError(f"No cached latents for validation scene {scene}; run prepare_latents.py for it")
        validation.extend([candidates[0], candidates[len(candidates) // 2]])
    if not training:
        raise ValueError(f"No training windows with cached latents in {args.latents}")
    print(f"{len(training)} training windows, validation scenes {sorted(val_scenes)}", flush=True)

    config = {
        "steps": args.steps,
        "lr": args.lr,
        "seed": SEED,
        "checkpoint": str(args.checkpoint.resolve()),
        "latents": str(args.latents.resolve()),
        "training_windows": len(training),
        "validation_windows": validation,
        "smoke": args.smoke,
    }
    if (run / "config.json").exists():
        assert json.loads((run / "config.json").read_text()) == config, "Run config differs; use a new --run folder"
    else:
        atomic_json(run / "config.json", config)

    encoder = build_encoder(cfg, args.checkpoint)

    # The feature stream must leave the Gaussians untouched: compare them before and after attaching it.
    probe = training[0]
    batch = make_batch(ds, probe, encoder)
    timestamps = batch["target"]["index"][0][:2]
    with torch.no_grad():
        base = encoder(batch["context"], 0, target_timestamps=timestamps)
    lifter = VAEFeatureLifter(encoder).cuda()
    context_latents = load_latents(args.latents, probe["scene"], batch["context"]["index"][0].tolist())[None]
    with torch.no_grad():
        check, _ = lifter(batch["context"], context_latents, timestamps)
    geometry_diff = max(
        float((getattr(base[t], k) - getattr(check[t], k)).abs().max())
        for t in timestamps.tolist()
        for k in ["means", "covariances", "harmonics", "opacities"]
    )
    assert geometry_diff < 1e-5, f"The feature stream changed the Gaussians (max abs diff {geometry_diff})"
    del base, check, batch, context_latents

    parameters = list(lifter.decoder.trainable_parameters())
    trainable = {id(p) for p in parameters}
    assert all(not p.requires_grad for p in encoder.parameters() if id(p) not in trainable)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.01)
    rng = np.random.default_rng(SEED)
    start_step, best = 0, math.inf

    latest = run / "latest.ckpt"
    if latest.exists():
        state = torch.load(str(latest), map_location="cpu")
        lifter.decoder.load_feature_state_dict(state["features"])
        optimizer.load_state_dict(state["optimizer"])
        start_step, best = state["step"], state["best_val_mse"]
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
        print(f"Resumed from step {start_step}", flush=True)

    if args.smoke:
        validation = [probe]
    if start_step == 0:
        initial = evaluate(lifter, ds, args.latents, validation)
        atomic_json(run / "initial_validation.json", initial)
        print(json.dumps({
            "initial_validation": initial,
            "geometry_max_abs_diff": geometry_diff,
            "trainable_parameters": sum(p.numel() for p in parameters),
        }), flush=True)

    started = time.monotonic()
    history = []
    for step in range(start_step + 1, args.steps + 1):
        if args.smoke:
            window, offsets = probe, [0, 1]
        else:
            window = training[int(rng.integers(len(training)))]
            # One context timestamp (even offset) and one in-between timestamp (odd offset).
            offsets = [int(rng.choice(np.arange(0, NUM_TARGET, 2))), int(rng.choice(np.arange(1, NUM_TARGET, 2)))]
        optimizer.zero_grad(set_to_none=True)
        rendered, teacher = predict(lifter, ds, args.latents, window, offsets)
        loss = F.mse_loss(rendered, teacher)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite feature loss")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        if step == start_step + 1:
            assert float(grad_norm) > 0
            assert all(p.grad is None for p in encoder.parameters() if id(p) not in trainable)
        optimizer.step()
        history.append(float(loss.detach()))
        del rendered, teacher, loss

        if step <= 5 or step % 10 == 0 or step == args.steps:
            elapsed = time.monotonic() - started
            status = {
                "step": step,
                "total_steps": args.steps,
                "train_latent_mse": history[-1],
                "mean_last_10": sum(history[-10:]) / len(history[-10:]),
                "grad_norm": float(grad_norm),
                "seconds_per_step": elapsed / (step - start_step),
                "gpu_peak_GiB": torch.cuda.max_memory_allocated() / 2**30,
            }
            with (run / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(status) + "\n")
            print(json.dumps(status), flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            result = evaluate(lifter, ds, args.latents, validation)
            with (run / "validation.jsonl").open("a") as f:
                f.write(json.dumps({"step": step, **result}) + "\n")
            if result["latent_mse"] < best:
                best = result["latent_mse"]
                atomic_torch_save(run / "best.ckpt", {
                    "step": step,
                    "features": lifter.decoder.feature_state_dict(),
                    "config": config,
                    "validation": result,
                })
            atomic_torch_save(latest, {
                "step": step,
                "features": lifter.decoder.feature_state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_val_mse": best,
                "numpy_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "config": config,
            })
            print(json.dumps({"step": step, "validation": result, "best_val_mse": best}), flush=True)

    if args.smoke and len(history) > 1:
        assert min(history[1:]) < history[0], "Feature loss did not decrease in smoke training"
    print(f"Done: step {args.steps}, best validation latent MSE {best:.5f} ({run / 'best.ckpt'})", flush=True)


if __name__ == "__main__":
    main()
