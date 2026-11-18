"""EyePACS images from the frozen manifest, for training and evaluation.

The manifest is the frozen partition table. Its SHA-256 is checked when the table is built
and nothing runs if it differs. Test and reserved_p4 are refused unless `phase4=True`, the
flag of the final evaluation.
Images are returned as uint8 tensors, which keeps the shared memory of DataLoader workers
small; conversion to float and retdeg happen on the GPU.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from retdx.data.labels import QUALITY_ORDER

SEALED = ("test", "reserved_p4")
OPEN = ("train", "val", "calib_T", "calib_C")
FIELD_COLUMNS = ("field_top", "field_bottom", "field_left", "field_right")


class ManifestMismatchError(RuntimeError):
    """The manifest on disk is not the frozen one."""


def sha256_of(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_table(
    manifest: str | Path,
    records: str | Path,
    expected_sha256: str,
    partitions: tuple[str, ...],
    phase4: bool = False,
    image_root: str | Path | None = None,
    partition_column: str = "partition",
) -> pd.DataFrame:
    """Join the frozen manifest with the preprocessing records, for the given partitions.

    `records` gives the crop path (`destination`, absolute or relative to `image_root`), the
    status and the field bands of every image. Raises if the manifest hash differs, if a
    sealed partition is asked for without `phase4`, or if an image has no usable crop.
    """
    if sha256_of(manifest) != expected_sha256:
        raise ManifestMismatchError(f"{manifest} does not match the frozen SHA-256 {expected_sha256}.")
    debug_names = {f"debug_{name}" for name in ("train", "val", "calib_T", "calib_C", "test")}
    if unknown := set(partitions) - set(OPEN) - set(SEALED) - debug_names:
        raise ValueError(f"Unknown partitions: {unknown}")
    if sealed := set(partitions) & set(SEALED):
        if not phase4:
            raise PermissionError(f"{sorted(sealed)} are sealed until the final evaluation (phase4=True).")
    table = pd.read_csv(manifest, dtype={"quality": "string", "partition": "string"})
    if partition_column != "partition":
        if (table["partition"] != "train").any():
            raise ValueError("A debug manifest may only hold train images.")
        table["partition"] = table[partition_column]
    table = table[table["partition"].isin(partitions)]
    crops = pd.read_csv(records, usecols=["image", "destination", "status", "size", *FIELD_COLUMNS])
    table = table.merge(crops, on="image", how="left", validate="one_to_one")
    if table["destination"].isna().any() or (table["status"] == "error").any():
        missing = table.loc[table["destination"].isna() | (table["status"] == "error"), "image"].head(5).tolist()
        raise ValueError(f"Images without a usable preprocessed crop, e.g. {missing}")
    if image_root is not None:
        root = Path(image_root)
        table["destination"] = [str(path if Path(path).is_absolute() else root / path) for path in table["destination"]]
    table["quality_index"] = table["quality"].map(QUALITY_ORDER).fillna(-1).astype(int)
    return table.reset_index(drop=True)


@dataclass(frozen=True)
class Augmentation:
    """Standard augmentation of regime (a): flips, small rotation, crop, mild colour jitter.

    No blur, noise or vignetting: those belong to retdeg.
    """

    horizontal_flip: bool = True
    vertical_flip: bool = True
    rotation_deg: float = 10.0
    crop_scale: tuple[float, float] = (0.9, 1.0)
    brightness: float = 0.1
    contrast: float = 0.1
    saturation: float = 0.1


def _augment(image: Image.Image, spec: Augmentation, rng: random.Random) -> Image.Image:
    from PIL import ImageEnhance

    # Both draws always happen, so the random stream does not depend on the switches.
    flip_h, flip_v = rng.random() < 0.5, rng.random() < 0.5
    if spec.horizontal_flip and flip_h:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if spec.vertical_flip and flip_v:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    image = image.rotate(rng.uniform(-spec.rotation_deg, spec.rotation_deg), Image.Resampling.BILINEAR)
    size = image.width
    side = round(size * math.sqrt(rng.uniform(*spec.crop_scale)))
    left, top = rng.randint(0, size - side), rng.randint(0, size - side)
    image = image.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.BILINEAR)
    for enhancer, amount in ((ImageEnhance.Brightness, spec.brightness), (ImageEnhance.Contrast, spec.contrast),
                             (ImageEnhance.Color, spec.saturation)):
        image = enhancer(image).enhance(rng.uniform(1 - amount, 1 + amount))
    return image


class FundusDataset(Dataset):
    """Items: uint8 image (3, S, S), referable label, quality index (-1 if no EyeQ), field bands.

    Geometric augmentation would move the field: the bands are returned only without
    augmentation, and retdeg estimates the field from the image otherwise.
    """

    def __init__(self, table: pd.DataFrame, size: int, augmentation: Augmentation | None = None, seed: int = 0):
        self.table = table.reset_index(drop=True)
        self.size = size
        self.augmentation = augmentation
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, index: int) -> dict:
        row = self.table.iloc[index]
        with Image.open(row["destination"]) as opened:
            image = opened.convert("RGB")
        if image.width != self.size:
            image = image.resize((self.size, self.size), Image.Resampling.BICUBIC)
        bands = torch.tensor([-1, -1, -1, -1], dtype=torch.long)
        if self.augmentation is not None:
            rng = random.Random(hash((self.seed, self.epoch, index)) & 0xFFFFFFFF)
            image = _augment(image, self.augmentation, rng)
        elif row["status"] != "fallback_full":
            scale = self.size / float(row["size"])
            bands = torch.tensor([round(float(row[c]) * scale) for c in FIELD_COLUMNS], dtype=torch.long)
        array = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1)
        return {
            "image": array,
            "label": torch.tensor(float(row["referable"])),
            "quality": torch.tensor(int(row["quality_index"])),
            "bands": bands,
            "index": torch.tensor(index),
        }
