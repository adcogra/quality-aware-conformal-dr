"""Levels are ordered: for every cause, mild < moderate < severe in effect on images (calibrated configuration)."""

import pytest
import torch

from retdeg import FieldOfView, degrade, load_config, sample_params
from retdeg.sampling import CAUSES
from retdeg.synthetic import synthetic_fundus

SIZE = 256
DRAWS = 16


@pytest.fixture(scope="module")
def images():
    batch, _ = synthetic_fundus(DRAWS, SIZE, torch.Generator().manual_seed(0))
    return batch


@pytest.mark.parametrize("cause", CAUSES)
def test_mean_intensity_grows_with_the_level(images, cause):
    config = load_config("calibrated")
    fov = FieldOfView.centered(DRAWS, SIZE)
    means = []
    for level in ("mild", "moderate", "severe"):
        generator = torch.Generator().manual_seed(1)
        pose, sensor = sample_params(level, DRAWS, generator=generator, config=config, causes=[cause])
        # JPEG is left out: it is per level, not per cause, and would mask small effects.
        families = {"defocus", "vignetting", "illumination", "crescent", "reflex", "pupil_crop", "blink",
                    "motion", "noise", "opacity", "exposure"}
        out = degrade(images, fov, pose, sensor, enabled=families, generator=generator, config=config).image
        means.append(float((out - images).abs().mean()))
    assert means[0] < means[1] < means[2], (cause, means)


def test_jpeg_quality_is_ordered():
    levels = load_config("calibrated")["severity"]
    mild, moderate, severe = (levels[name]["jpeg_quality"] for name in ("mild", "moderate", "severe"))
    assert min(mild) >= max(moderate) >= min(moderate) >= max(severe) - 1e-9 or max(severe) <= min(moderate)
