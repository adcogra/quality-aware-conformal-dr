"""Measure how much lesion area survives retdeg, using the IDRiD segmentation masks.

Supports choosing the training threshold on visible retina. Only the retinal area is
considered: a lesion counts as visible if it falls in pixels still showing retina, even when
blur or low contrast would make it hard to see, so these numbers are an upper bound.

Visible retina is measured against each image's real field of view (circle minus the bands
the camera cut off). Two regimes are reported: evaluation, with the full range of each
level, and training, where `truncate_to_visible` moves every acquisition below the threshold
into a target range of visible retina. Two training variants are compared: the approved one
(threshold 50%, target uniform in 60-80%) and the previous one, with the target at the
threshold itself. The share of truncated acquisitions per level is the effective mixture,
and the proposed training mixture of levels is applied to the per-level results.

IDRiD is never used for training or as an external test.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from retdeg import (
    SEVERITIES,
    TRAINING_MIN_VISIBLE_FRACTION,
    TRAINING_TRUNCATION_TARGET,
    FieldOfView,
    field_support,
    load_config,
    sample_params,
    truncate_to_visible,
    visible_fraction,
)
from retdeg.geometry import normalized_grid, unoccluded
from retdx.data.preprocess import ANALYSIS_SIZE, FieldOfView as PixelFov, crop_to_fov, estimate_fov

LESIONS = {"1. Microaneurysms": "MA", "2. Haemorrhages": "HE", "3. Hard Exudates": "EX", "4. Soft Exudates": "SE"}
# name: (threshold, target range for the truncated draws)
TRAINING_REGIMES = {
    "training_target_60_80": (TRAINING_MIN_VISIBLE_FRACTION, TRAINING_TRUNCATION_TARGET),
    "training_at_threshold": (TRAINING_MIN_VISIBLE_FRACTION, (TRAINING_MIN_VISIBLE_FRACTION,) * 2),
}
# Training mixture: share of degraded
# samples, and of each level among them.
DEGRADED_SHARE = 0.5
LEVEL_MIX = {"mild": 0.50, "moderate": 0.35, "severe": 0.15}


def extract_once(archive: Path, target: Path) -> None:
    """Extract an archive to its own folder; zipfile keeps members inside the target."""
    if target.exists():
        return
    target.mkdir(parents=True)
    with zipfile.ZipFile(archive) as opened:
        opened.extractall(target)


def load_sample(image_path: Path, lesion_dirs: dict[str, Path], size: int) -> dict | None:
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    small = image.copy()
    small.thumbnail((ANALYSIS_SIZE, ANALYSIS_SIZE))
    ratio = image.width / small.width
    found = estimate_fov(np.asarray(small.convert("L")))
    fov = PixelFov(found.cx * ratio, found.cy * ratio, found.radius * ratio, found.status, found.residual)
    cropped = np.asarray(crop_to_fov(image, fov, size)).copy()

    stem = image_path.stem
    masks = {}
    for folder, code in lesion_dirs.items():
        path = folder / f"{stem}_{code}.tif"
        if not path.exists():
            continue
        with Image.open(path) as opened:
            binary = opened.convert("L").point(lambda value: 255 if value > 0 else 0).convert("RGB")
        masks[code] = np.asarray(crop_to_fov(binary, fov, size))[..., 0] > 127
    return {"name": stem, "image": cropped, "masks": masks, "fov_status": found.status}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/idrid/A. Segmentation.zip"))
    parser.add_argument("--extract-to", type=Path, default=Path("data/idrid/extracted_A"))
    parser.add_argument("--cropped-to", type=Path, default=Path("data/idrid/cropped"))
    parser.add_argument("--output", type=Path, default=Path("results/retdeg_lesion_visibility"))
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--draws", type=int, default=200, help="Acquisitions per image and level")
    parser.add_argument("--seed", type=int, default=20261107)
    args = parser.parse_args()

    extract_once(args.archive, args.extract_to)
    images = sorted(args.extract_to.rglob("1. Original Images/**/*.jpg"))
    print(f"images={len(images)}")

    groundtruth = {}
    for folder in args.extract_to.rglob("2. All Segmentation Groundtruths/*/*"):
        if folder.is_dir() and folder.name in LESIONS:
            groundtruth.setdefault(folder.parent.name, {})[folder] = LESIONS[folder.name]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = load_config()
    args.cropped_to.mkdir(parents=True, exist_ok=True)
    rows = []
    fov_status = {}
    support_share = []
    regimes = [("evaluation", None, None), *[(name, *spec) for name, spec in TRAINING_REGIMES.items()]]
    for image_path in images:
        set_name = image_path.parent.name
        sample = load_sample(image_path, groundtruth.get(set_name, {}), args.size)
        fov_status[sample["fov_status"]] = fov_status.get(sample["fov_status"], 0) + 1
        Image.fromarray(sample["image"]).save(args.cropped_to / f"{sample['name']}.png")

        combined = np.zeros((args.size, args.size), dtype=bool)
        for mask in sample["masks"].values():
            combined |= mask
        masks = {**sample["masks"], "any": combined}
        tensors = {code: torch.from_numpy(mask).to(device) for code, mask in masks.items() if mask.any()}

        image = torch.from_numpy(sample["image"]).to(device).permute(2, 0, 1)[None].float() / 255
        single = FieldOfView.centered(1, args.size, device)
        support = field_support(image, single)
        circle = torch.hypot(*normalized_grid(single, args.size, args.size)) <= 1
        support_share.append((support.sum() / circle.sum()).item())

        fov = FieldOfView.centered(args.draws, args.size, device)
        supports = support.expand(args.draws, -1, -1)
        x, y = normalized_grid(fov, args.size, args.size)
        for severity in SEVERITIES:
            levels = [severity] * args.draws
            generator = torch.Generator(device).manual_seed(args.seed + hash_level(severity))
            free, _ = sample_params(severity, args.draws, generator=generator, device=device)
            for regime, threshold, target in regimes:
                pose, truncated = free, torch.zeros(args.draws, dtype=torch.bool, device=device)
                if threshold is not None:
                    pose, truncated = truncate_to_visible(
                        free, levels, threshold, generator, config, support=supports, fov=fov, target_range=target
                    )
                valid = supports & unoccluded(pose, x, y, config["model"])
                retina = visible_fraction(pose, config, support=supports, fov=fov)
                retina_circle = visible_fraction(pose, config)
                for code, mask in tensors.items():
                    visible = (valid & mask).sum(dim=(-2, -1)).float() / (mask & support[0]).sum().clamp(min=1)
                    rows.append(
                        pd.DataFrame(
                            {
                                "image": sample["name"],
                                "severity": severity,
                                "regime": regime,
                                "lesion": code,
                                "truncated": truncated.cpu().numpy(),
                                "retina_visible": retina.cpu().numpy(),
                                "retina_visible_circle": retina_circle.cpu().numpy(),
                                "lesion_visible": visible.cpu().numpy(),
                            }
                        )
                    )

    print(f"fov_status={fov_status}")
    share = pd.Series(support_share)
    print(f"real field / circle: mean={share.mean():.3f} min={share.min():.3f} max={share.max():.3f}")
    data = pd.concat(rows, ignore_index=True)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"field_share_of_circle": share}).describe().to_csv(args.output / "field_share.csv")

    evaluation = data[data["regime"] == "evaluation"]
    summary = (
        evaluation.groupby(["severity", "lesion"])
        .agg(
            retina_visible=("retina_visible", "mean"),
            retina_visible_circle=("retina_visible_circle", "mean"),
            retina_under_half=("retina_visible", lambda v: (v < 0.5).mean()),
            lesion_mean=("lesion_visible", "mean"),
            lesion_p05=("lesion_visible", lambda v: v.quantile(0.05)),
            lesion_p50=("lesion_visible", "median"),
            samples=("lesion_visible", "size"),
        )
        .reindex(SEVERITIES, level=0)
    )
    summary.to_csv(args.output / "summary_by_severity.csv")
    print(summary.round(3).to_string())

    any_lesion = data[data["lesion"] == "any"]
    rows = []
    for regime in TRAINING_REGIMES:
        for severity in SEVERITIES:
            subset = any_lesion[(any_lesion["regime"] == regime) & (any_lesion["severity"] == severity)]
            rows.append(
                {
                    "regime": regime,
                    "severity": severity,
                    "truncated_fraction": subset["truncated"].mean(),
                    "retina_mean": subset["retina_visible"].mean(),
                    "retina_min": subset["retina_visible"].min(),
                    "lesion_mean": subset["lesion_visible"].mean(),
                    "lesion_p05": subset["lesion_visible"].quantile(0.05),
                    "under_half_lesion": (subset["lesion_visible"] < 0.5).mean(),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(args.output / "thresholds.csv", index=False)
    print(table.round(3).to_string(index=False))

    # Proposed mixture: weighted over levels, then over degraded and clean samples. Clean
    # samples show the whole lesion, so they never count as hiding more than half.
    mixture = []
    for regime in TRAINING_REGIMES:
        per_level = table[table["regime"] == regime].set_index("severity")
        degraded = sum(LEVEL_MIX[level] * per_level.loc[level, "under_half_lesion"] for level in SEVERITIES)
        truncated = sum(LEVEL_MIX[level] * per_level.loc[level, "truncated_fraction"] for level in SEVERITIES)
        mixture.append(
            {
                "regime": regime,
                "degraded_share": DEGRADED_SHARE,
                **{f"mix_{level}": LEVEL_MIX[level] for level in SEVERITIES},
                "truncated_of_degraded": truncated,
                "under_half_lesion_of_degraded": degraded,
                "under_half_lesion_of_all": DEGRADED_SHARE * degraded,
            }
        )
    mixture = pd.DataFrame(mixture)
    mixture.to_csv(args.output / "training_mixture.csv", index=False)
    print(mixture.round(4).to_string(index=False))
    any_lesion = any_lesion[any_lesion["regime"] == "evaluation"]

    edges = np.linspace(0, 1, 11)
    binned = any_lesion.assign(bin=pd.cut(any_lesion["retina_visible"], edges, include_lowest=True))
    curve = binned.groupby("bin", observed=True)["lesion_visible"].agg(
        mean="mean", p05=lambda v: v.quantile(0.05), p95=lambda v: v.quantile(0.95), samples="size"
    )
    curve.to_csv(args.output / "lesion_vs_retina.csv")
    print(curve.round(3).to_string())

    centers = [interval.mid for interval in curve.index]
    figure, axis = plt.subplots(figsize=(5, 3.6))
    axis.plot(centers, curve["mean"], marker="o", label="Mean")
    axis.fill_between(centers, curve["p05"], curve["p95"], alpha=0.25, label="5th-95th percentile")
    axis.plot([0, 1], [0, 1], linestyle=":", color="gray", label="Proportional")
    axis.axvline(0.5, linestyle="--", color="black", linewidth=1, label="Training threshold")
    axis.axvspan(*TRAINING_TRUNCATION_TARGET, color="tab:green", alpha=0.12, label="Target of truncated draws")
    axis.set_xlabel("Visible retina (fraction of the field)")
    axis.set_ylabel("Visible lesion area (fraction)")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(args.output / "lesion_vs_retina.png", dpi=200)
    figure.savefig(args.output / "lesion_vs_retina.pdf")


def hash_level(severity: str) -> int:
    """Stable per-level offset, because Python's own string hash changes between runs."""
    return SEVERITIES.index(severity) * 1000


if __name__ == "__main__":
    main()
