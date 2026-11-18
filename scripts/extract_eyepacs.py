"""Open the outer zips of the Kaggle download and extract the images.

Kaggle wraps each part of the split archive in its own zip. This script checks each outer
member (CRC and size against the Kaggle listing) before writing the inner part, then reads
the inner parts as one archive. Standard library only, plus check_split_zip in this folder.

Usage: extract_eyepacs.py <eyepacs_root>
"""

from __future__ import annotations

import io
import shutil
import sys
import zipfile
from pathlib import Path

from check_split_zip import ConcatenatedParts

# Sizes from `kaggle competitions files diabetic-retinopathy-detection`, 2026-11-06.
FULL_PART = 8_388_608_000
EXPECTED_SIZES = {
    **{f"train.zip.00{i}": FULL_PART for i in range(1, 5)},
    "train.zip.005": 1_434_013_506,
    **{f"test.zip.00{i}": FULL_PART for i in range(1, 7)},
    "test.zip.007": 2_957_950_430,
}
EXPECTED_IMAGES = {"train": 35126, "test": 53576}


def extract_inner_part(root: Path, name: str, inner_dir: Path) -> None:
    """Write the inner part; zipfile raises on a CRC mismatch when the member ends."""
    target = inner_dir / name
    expected = EXPECTED_SIZES[name]
    if target.exists() and target.stat().st_size == expected:
        print(f"{name}: already extracted", flush=True)
        return
    with zipfile.ZipFile(root / name) as outer:
        members = outer.namelist()
        if members != [name]:
            raise ValueError(f"{name}: unexpected members {members}")
        temporary = target.with_suffix(target.suffix + ".partial")
        with outer.open(name) as source, temporary.open("wb") as destination:
            shutil.copyfileobj(source, destination, 16 * 1024 * 1024)
    if temporary.stat().st_size != expected:
        raise ValueError(f"{name}: size {temporary.stat().st_size}, expected {expected}")
    temporary.rename(target)
    print(f"{name}: extracted, size matches Kaggle", flush=True)


def extract_images(split: str, inner_dir: Path, images_dir: Path) -> None:
    """Extract the images of one split, checking each CRC and the total count."""
    parts = sorted(inner_dir.glob(f"{split}.zip.*[0-9]"))
    stream = io.BufferedReader(ConcatenatedParts(parts), buffer_size=16 * 1024 * 1024)
    target = images_dir / split
    target.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(stream) as archive:
        for member in archive.infolist():
            if member.is_dir() or not member.filename.lower().endswith(".jpeg"):
                continue
            destination = target / Path(member.filename).name
            if not (destination.exists() and destination.stat().st_size == member.file_size):
                with archive.open(member) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
            count += 1
            if count % 5000 == 0:
                print(f"{split}: {count} images", flush=True)
    print(f"{split}: {count} images, expected {EXPECTED_IMAGES[split]}", flush=True)
    if count != EXPECTED_IMAGES[split]:
        raise ValueError(f"{split}: found {count} images, expected {EXPECTED_IMAGES[split]}")


def main() -> int:
    root = Path(sys.argv[1])
    inner_dir = root / "inner"
    inner_dir.mkdir(exist_ok=True)
    for name in EXPECTED_SIZES:
        extract_inner_part(root, name, inner_dir)
    for split in EXPECTED_IMAGES:
        extract_images(split, inner_dir, root / "images")
    return 0


if __name__ == "__main__":
    sys.exit(main())
