"""Is retdeg on the GPU the same distribution as on the CPU, where it was calibrated?

On a sample of train images, parameters are
drawn once on the CPU and applied on both devices:

- per pixel, with the deterministic families (all but sensor noise and the random
  illumination field, whose random streams cannot match across devices), JPEG included:
  mean and p99 of |CPU - GPU|;
- per descriptor, with every family: Wasserstein distance between CPU and GPU outputs,
  normalised as in the calibration, against the floor of two CPU runs with different noise
  seeds (same parameters);
- the same for each cause alone, to locate a non-equivalent cause.

Usage: python scripts/check_retdeg_devices.py --debug-subset DIR --output DIR [--n 600]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import wasserstein_distance

from retdeg import ALL_FAMILIES, FieldOfView, degrade, load_config, sample_params, support_from_bands
from retdeg.descriptors import DESCRIPTORS, describe
from retdeg.sampling import CAUSES

STOCHASTIC = {"noise", "illumination"}


def load(rows, root: Path, size: int):
    arrays = [np.asarray(Image.open(root / row["destination"]).convert("RGB").resize((size, size))) for row in rows]
    images = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float() / 255
    fov = FieldOfView.centered(len(rows), size)
    scale = size / np.array([float(row["size"]) for row in rows])

    def band(column):
        return torch.from_numpy(np.round(np.array([float(row[column]) for row in rows]) * scale).astype(np.int64))

    support = support_from_bands(fov, size, size, band("field_top"), band("field_bottom"), band("field_left"), band("field_right"))
    return images, fov, support


def run(images, fov, support, pose, sensor, config, families, device, seed):
    generator = torch.Generator(device).manual_seed(seed)
    out = degrade(images.to(device), fov.to(device), pose.to(device), sensor.to(device), enabled=families,
                  generator=generator, config=config, support=support.to(device))
    return out.image.cpu()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug-subset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n", type=int, default=600)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261110)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("A GPU is needed for this check.")

    with open(args.debug_subset / "records.csv", newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["partition"] == "train"][: args.n]
    config = load_config("calibrated")
    deterministic = set(ALL_FAMILIES) - STOCHASTIC
    levels_all = [("mild", "moderate", "severe")[i % 3] for i in range(len(rows))]
    plans = [("all causes", None)] + [(cause, [cause]) for cause in CAUSES]
    results = []
    for name, causes in plans:
        pixel_diffs, descriptors = [], {"cpu": [], "gpu": [], "cpu2": []}
        for start in range(0, len(rows), args.batch):
            chunk = rows[start : start + args.batch]
            images, fov, support = load(chunk, args.debug_subset, args.size)
            generator = torch.Generator().manual_seed(args.seed + start)
            pose, sensor = sample_params(levels_all[start : start + len(chunk)], generator=generator, config=config, causes=causes)
            cpu_det = run(images, fov, support, pose, sensor, config, deterministic, "cpu", 1)
            gpu_det = run(images, fov, support, pose, sensor, config, deterministic, "cuda", 1)
            pixel_diffs.append((cpu_det - gpu_det).abs().flatten())
            for label, device, seed in (("cpu", "cpu", 1), ("gpu", "cuda", 1), ("cpu2", "cpu", 2)):
                full = run(images, fov, support, pose, sensor, config, set(ALL_FAMILIES), device, seed)
                described = describe(full, fov, support)
                descriptors[label].append({k: v.numpy() for k, v in described.items()})
        diffs = torch.cat(pixel_diffs)
        merged = {label: {k: np.concatenate([d[k] for d in parts]) for k in DESCRIPTORS} for label, parts in descriptors.items()}
        spreads = {k: np.std(np.concatenate([merged["cpu"][k], merged["gpu"][k]])) or 1.0 for k in DESCRIPTORS}
        cpu_gpu = {k: wasserstein_distance(merged["cpu"][k], merged["gpu"][k]) / spreads[k] for k in DESCRIPTORS}
        floor = {k: wasserstein_distance(merged["cpu"][k], merged["cpu2"][k]) / spreads[k] for k in DESCRIPTORS}
        results.append({"plan": name, "pixel_mean": float(diffs.mean()), "pixel_p99": float(torch.quantile(diffs[:: max(len(diffs) // 2_000_000, 1)], 0.99)),
                        "pixel_max": float(diffs.max()), "wasserstein_cpu_gpu": float(np.mean(list(cpu_gpu.values()))),
                        "wasserstein_floor_cpu_cpu": float(np.mean(list(floor.values()))),
                        **{f"w_{k}": round(float(v), 5) for k, v in cpu_gpu.items()}})
        print(results[-1], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.output / "retdeg_devices.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"output={args.output / 'retdeg_devices.csv'}")


if __name__ == "__main__":
    main()
