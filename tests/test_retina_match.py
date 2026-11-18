"""Tests for the vessel-based duplicate check."""

import io

import numpy as np
import pytest
import torch
from PIL import Image, ImageEnhance

from retdeg.synthetic import synthetic_fundus
from retdx.data.retina_match import keypoints, match_inliers, vessel_descriptor


@pytest.fixture(scope="module")
def fundi() -> list[Image.Image]:
    images, _ = synthetic_fundus(4, 512, torch.Generator().manual_seed(0))
    arrays = (images.permute(0, 2, 3, 1).clamp(0, 1) * 255).round().byte().numpy()
    return [Image.fromarray(array) for array in arrays]


def altered(image: Image.Image) -> Image.Image:
    """Recompressed, darker, rescaled by 10% and shifted: still the same photograph."""
    darker = ImageEnhance.Brightness(image).enhance(0.75)
    scaled = darker.resize((563, 563), Image.Resampling.BICUBIC).crop((30, 20, 542, 532))
    buffer = io.BytesIO()
    scaled.save(buffer, "JPEG", quality=35)
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")


def test_altered_copy_keeps_many_inliers(fundi):
    result = match_inliers(keypoints(fundi[0]), keypoints(altered(fundi[0])))
    assert result.inliers >= 40
    assert result.cells >= 8
    assert result.scale == pytest.approx(1.1, abs=0.05)
    assert abs(result.rotation_deg) < 2


def test_different_retinas_cover_few_cells():
    """Synthetic fundi share a symmetric disc and similar vessels: the hardest negatives here."""
    images, _ = synthetic_fundus(8, 512, torch.Generator().manual_seed(0))
    arrays = (images.permute(0, 2, 3, 1).clamp(0, 1) * 255).round().byte().numpy()
    found = [keypoints(Image.fromarray(array)) for array in arrays]
    for i in range(len(found)):
        for j in range(i + 1, len(found)):
            assert match_inliers(found[i], found[j]).cells <= 5


def test_vessel_descriptor_finds_the_altered_copy(fundi):
    query = vessel_descriptor(altered(fundi[0]))
    scores = [float(query @ vessel_descriptor(image)) for image in fundi]
    assert int(np.argmax(scores)) == 0
    assert np.linalg.norm(query) == pytest.approx(1, abs=1e-5)


def test_black_image_is_handled():
    black = Image.new("RGB", (512, 512))
    assert np.all(vessel_descriptor(black) == 0)
    assert match_inliers(keypoints(black), keypoints(black)).inliers == 0


def test_shared_camera_dust_does_not_match_different_retinas(fundi):
    """Version 2 confirmed different eyes through bright dust spots at fixed positions."""
    rng = np.random.default_rng(0)
    spots = [(int(x), int(y)) for x, y in rng.uniform(120, 400, size=(40, 2))]

    def dusty(image: Image.Image) -> Image.Image:
        array = np.asarray(image).copy()
        yy, xx = np.mgrid[:512, :512]
        for x, y in spots:
            array[np.hypot(xx - x, yy - y) <= 4] = 250
        return Image.fromarray(array)

    for other in fundi[1:]:
        assert match_inliers(keypoints(dusty(fundi[0])), keypoints(dusty(other))).cells <= 5
