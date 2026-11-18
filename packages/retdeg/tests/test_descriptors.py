"""Each quality descriptor moves in the expected direction under the matching artefact."""

import pytest
import torch
import torch.nn.functional as F

from retdeg import FieldOfView, field_support
from retdeg.descriptors import DESCRIPTORS, describe
from retdeg.synthetic import synthetic_fundus

SIZE = 256


@pytest.fixture(scope="module")
def clean():
    images, _ = synthetic_fundus(4, SIZE, torch.Generator().manual_seed(0))
    fov = FieldOfView.centered(4, SIZE)
    return images, fov, field_support(images, fov)


def measure(images, fov, support):
    return describe(images, fov, support)


def grid(fov):
    axis = (torch.arange(SIZE) - (SIZE - 1) / 2) / (SIZE / 2)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return x, y


def test_returns_one_finite_value_per_image(clean):
    values = measure(*clean)
    assert set(values) == set(DESCRIPTORS)
    for name, value in values.items():
        assert value.shape == (4,), name
        assert torch.isfinite(value).all(), name


def test_blur_lowers_sharpness(clean):
    images, fov, support = clean
    blurred = F.avg_pool2d(images, 7, stride=1, padding=3) * support[:, None]
    assert (measure(blurred, fov, support)["sharpness"] < 0.5 * measure(*clean)["sharpness"]).all()


def test_darkening_lowers_brightness_and_visible_field(clean):
    images, fov, support = clean
    dark = images * 0.1
    before, after = measure(*clean), measure(dark, fov, support)
    assert (after["brightness"] < before["brightness"]).all()
    assert (after["visible_field"] < before["visible_field"]).all()


def test_vignetting_raises_non_uniformity(clean):
    images, fov, support = clean
    x, y = grid(fov)
    falloff = (1 - 0.7 * (x**2 + y**2)).clamp(min=0.2)
    vignetted = images * falloff
    assert (measure(vignetted, fov, support)["non_uniformity"] > measure(*clean)["non_uniformity"] + 0.05).all()


def test_blink_lowers_visible_field(clean):
    images, fov, support = clean
    x, y = grid(fov)
    lid = (y < -0.2).float()
    closed = images * (1 - lid)
    after = measure(closed, fov, support)["visible_field"]
    assert (after < measure(*clean)["visible_field"] - 0.2).all()


def test_haze_lowers_detail_contrast(clean):
    images, fov, support = clean
    hazy = (0.5 * images + 0.5 * images.mean(dim=(-2, -1), keepdim=True)) * support[:, None]
    assert (measure(hazy, fov, support)["detail_contrast"] < 0.7 * measure(*clean)["detail_contrast"]).all()


def test_white_crescent_raises_peripheral_reflex(clean):
    images, fov, support = clean
    x, y = grid(fov)
    crescent = ((torch.hypot(x, y) > 0.82) & (y > 0.2)).float()
    reflex = images * (1 - crescent) + 0.9 * crescent
    reflex = reflex * support[:, None]
    before, after = measure(*clean)["peripheral_reflex"], measure(reflex, fov, support)["peripheral_reflex"]
    assert (before < 0.01).all()
    assert (after > 0.1).all()


def test_noise_does_not_make_a_blurred_image_sharp(clean):
    """Sensor noise adds pixel-level variance; sharpness must still see the blur."""
    images, fov, support = clean
    blurred = F.avg_pool2d(images, 7, stride=1, padding=3)
    noisy = (blurred + 0.02 * torch.randn(blurred.shape, generator=torch.Generator().manual_seed(0))).clamp(0, 1)
    noisy = noisy * support[:, None]
    assert (measure(noisy, fov, support)["sharpness"] < measure(*clean)["sharpness"]).all()
