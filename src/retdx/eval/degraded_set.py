"""Deterministic degraded evaluation set for H2.

Each image and level gets its own seed, from the SHA-256 of "image|level|global seed", so the
degradation of an image does not depend on batch order, loader workers or the other images.
The set is generated once with the frozen retdeg configuration (full range, no truncation),
written as lossless PNG, and listed in a manifest with the seed, the visible fraction and the
SHA-256 of every file. The hash of the manifest identifies the set; every model reads the
same files. An existing set is reused only if its manifest matches the request and every
file still has its recorded hash.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MANIFEST = "degraded_manifest.csv"
FIELDS = ["image", "level", "seed", "visible_fraction", "path", "sha256"]
POSE_FIELDS = ["delta_x_mm", "delta_y_mm", "delta_d_mm", "theta_x_deg", "theta_y_deg", "pupil_mm"]


def image_seed(image: str, level: str, global_seed: int) -> int:
    digest = hashlib.sha256(f"{image}|{level}|{global_seed}".encode()).hexdigest()
    return int(digest[:15], 16)  # < 2**60, valid for torch generators


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def set_hash(manifest: Path) -> str:
    return file_sha256(manifest)


def _load(path: Path, size: int) -> torch.Tensor:
    with Image.open(path) as opened:
        image = opened.convert("RGB")
        if image.width != size:
            image = image.resize((size, size), Image.Resampling.BICUBIC)
        array = np.asarray(image, dtype=np.uint8).copy()
    return torch.from_numpy(array).permute(2, 0, 1).float() / 255


def _check_existing(out_dir: Path, wanted: list[tuple[str, str, int]]) -> bool:
    manifest = out_dir / MANIFEST
    if not manifest.exists():
        return False
    with open(manifest, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if [(r["image"], r["level"], int(r["seed"])) for r in rows] != wanted:
        raise ValueError(f"{manifest} exists but was built for other images, levels or seed; use a new directory.")
    for r in rows:
        if file_sha256(out_dir / r["path"]) != r["sha256"]:
            raise ValueError(f"{out_dir / r['path']} does not match its recorded SHA-256.")
    return True


def build_degraded_set(images: list[str], paths: list[Path], levels: tuple[str, ...], out_dir: Path, global_seed: int,
                       size: int, device, config: str = "calibrated", record_pose: bool = False,
                       ) -> tuple[dict[str, list[Path]], str]:
    """Degrade every image at every level once; returns the file of each (level -> paths) and the set hash.

    With `record_pose`, the manifest also lists the sampled pose of every image (POSE_FIELDS),
    for the analysis against the pose errors of `pose_stress`.
    """
    from retdeg import FieldOfView, degrade, field_support, load_config, sample_params, visible_fraction

    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = [(name, level, image_seed(name, level, global_seed)) for level in levels for name in images]
    if not _check_existing(out_dir, wanted):
        cfg = load_config(config)
        source = dict(zip(images, paths, strict=True))
        rows = []
        for name, level, seed in wanted:
            image = _load(source[name], size)[None].to(device)
            generator = torch.Generator(device).manual_seed(seed)
            fov = FieldOfView.centered(1, size, device)
            support = field_support(image, fov)
            pose, sensor = sample_params([level], generator=generator, device=device, config=cfg,
                                         min_visible_fraction=None, support=support, fov=fov)
            visible = float(visible_fraction(pose, cfg, support=support, fov=fov)[0])
            result = degrade(image, fov, pose, sensor, generator=generator, config=cfg, support=support).image[0]
            array = (result.clamp(0, 1).permute(1, 2, 0) * 255).round().byte().cpu().numpy()
            relative = Path(level) / f"{name}.png"
            (out_dir / level).mkdir(exist_ok=True)
            Image.fromarray(array).save(out_dir / relative)
            row = {"image": name, "level": level, "seed": seed, "visible_fraction": round(visible, 6),
                   "path": relative.as_posix(), "sha256": file_sha256(out_dir / relative)}
            if record_pose:
                row |= {field: round(float(getattr(pose, field)[0]), 6) for field in POSE_FIELDS}
            rows.append(row)
        with open(out_dir / MANIFEST, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS + (POSE_FIELDS if record_pose else []))
            writer.writeheader()
            writer.writerows(rows)
    by_level = {level: [out_dir / level / f"{name}.png" for name in images] for level in levels}
    return by_level, set_hash(out_dir / MANIFEST)
