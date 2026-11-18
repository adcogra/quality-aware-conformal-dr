"""Tests for near-duplicate detection."""

import io

import numpy as np
from PIL import Image, ImageEnhance

from retdx.data.duplicates import candidate_pairs, correlation, perceptual_hash, standardise, thumbnail


def fundus(seed: int, size: int = 256) -> Image.Image:
    """Bright disc with random vessels-like texture, different for each seed."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    radius = np.hypot(xx - size / 2, yy - size / 2)
    texture = np.zeros((size, size))
    for _ in range(12):
        cx, cy, sigma = rng.uniform(0, size, 2).tolist() + [rng.uniform(8, 40)]
        texture += rng.uniform(-60, 60) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
    gray = np.where(radius <= size / 2, 120 + texture, 0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([gray] * 3, axis=-1))


def describe(image: Image.Image):
    thumb = thumbnail(image)
    return perceptual_hash(thumb), standardise(thumb)


def bits(a, b) -> int:
    return int(np.bitwise_count(np.uint64(a) ^ np.uint64(b)))


def test_recompressed_and_brightened_copy_is_a_duplicate():
    original = fundus(0)
    buffer = io.BytesIO()
    ImageEnhance.Brightness(original).enhance(1.15).save(buffer, "JPEG", quality=40)
    copy = Image.open(io.BytesIO(buffer.getvalue()))
    (h1, t1), (h2, t2) = describe(original), describe(copy)
    assert bits(h1, h2) <= 4
    assert correlation(t1, t2) > 0.97


def test_different_images_are_not_duplicates():
    (h1, t1), (h2, t2) = describe(fundus(0)), describe(fundus(1))
    assert correlation(t1, t2) < 0.9
    assert bits(h1, h2) > 4


def test_candidate_pairs_finds_each_pair_once():
    hashes = np.array([0b0000, 0b0001, 0b1111_0000, 0b1111_0001, 0b1010_1010_1010], dtype=np.uint64)
    i, j, distance = candidate_pairs(hashes, max_distance=1, block=2)
    assert sorted(zip(i.tolist(), j.tolist(), strict=True)) == [(0, 1), (2, 3)]
    assert distance.tolist() == [1, 1]
