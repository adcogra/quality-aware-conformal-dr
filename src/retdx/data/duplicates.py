"""Near-duplicate detection for the partition audit.

Two steps: a 64-bit perceptual hash (DCT of a 32x32 grey thumbnail) finds candidate pairs
cheaply, and the correlation of the standardised thumbnails inside the field of view
confirms them. Fundus photographs look alike at low resolution, so the hash alone would
flag many pairs of different eyes; the correlation separates them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn

THUMB = 32
_HASH_BLOCK = 8


def _field(size: int = THUMB) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    centre = (size - 1) / 2
    return np.hypot(xx - centre, yy - centre) <= size / 2 - 1


FIELD = _field()


def thumbnail(image: Image.Image) -> np.ndarray:
    """32x32 grey thumbnail in [0, 255], float32."""
    return np.asarray(image.convert("L").resize((THUMB, THUMB), Image.Resampling.BOX), dtype=np.float32)


def perceptual_hash(thumb: np.ndarray) -> np.uint64:
    """pHash: signs of the 8x8 lowest DCT frequencies against their median, DC excluded."""
    block = dctn(thumb.astype(np.float64), norm="ortho")[:_HASH_BLOCK, :_HASH_BLOCK].flatten()
    bits = block[1:] > np.median(block[1:])
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return np.uint64(value)


def standardise(thumb: np.ndarray) -> np.ndarray:
    """Zero mean, unit variance inside the field; zero outside. Flat images stay zero."""
    values = thumb[FIELD]
    spread = values.std()
    out = np.zeros_like(thumb, dtype=np.float32)
    if spread > 1e-6:
        out[FIELD] = (values - values.mean()) / spread
    return out


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two standardised thumbnails over the field."""
    return float((a[FIELD] * b[FIELD]).mean())


def describe_file(path: str | Path) -> tuple[np.uint64, np.ndarray]:
    with Image.open(path) as opened:
        thumb = thumbnail(opened)
    return perceptual_hash(thumb), standardise(thumb)


def iter_candidate_pairs(hashes: np.ndarray, max_distance: int, block: int = 256):
    """Yield, block by block, the pairs i < j whose hashes differ in at most `max_distance` bits."""
    hashes = np.asarray(hashes, dtype=np.uint64)
    for start in range(0, len(hashes), block):
        rows = hashes[start : start + block]
        distance = np.bitwise_count(rows[:, None] ^ hashes[None, start:])
        i, j = np.nonzero(distance <= max_distance)
        keep = j > i
        i, j = i[keep], j[keep]
        yield i + start, j + start, distance[i, j].astype(np.int16)


def candidate_pairs(hashes: np.ndarray, max_distance: int, block: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All pairs i < j whose hashes differ in at most `max_distance` bits."""
    parts = list(iter_candidate_pairs(hashes, max_distance, block))
    if not parts:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=np.int16)
    return tuple(np.concatenate(column) for column in zip(*parts, strict=True))
