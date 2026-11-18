"""Behavioural tests for the degradation model, on synthetic images."""

from dataclasses import replace

import pytest
import torch

from retdeg import (
    support_from_bands,
    ALL_FAMILIES,
    SEVERITIES,
    TRAINING_MIN_VISIBLE_FRACTION,
    TRAINING_TRUNCATION_TARGET,
    AcquisitionPose,
    FieldOfView,
    SensorParams,
    degrade,
    field_support,
    sample_params,
    truncate_to_visible,
    visible_fraction,
)
from retdeg.model import lesion_visibility, linear_to_srgb, srgb_to_linear
from retdeg.synthetic import synthetic_fundus

SIZE = 128
DETERMINISTIC = set(ALL_FAMILIES) - {"noise", "illumination", "jpeg"}
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module")
def batch():
    return synthetic_fundus(4, SIZE, torch.Generator().manual_seed(0))


def nominal_with(**changes) -> AcquisitionPose:
    pose = AcquisitionPose.nominal(1)
    return replace(pose, **{key: torch.tensor([float(value)]) for key, value in changes.items()})


def laplacian_variance(image: torch.Tensor, fov_radius: float = 0.8) -> float:
    gray = image.mean(dim=1, keepdim=True)
    kernel = torch.tensor([[[[0.0, 1, 0], [1, -4, 1], [0, 1, 0]]]])
    response = torch.nn.functional.conv2d(gray, kernel)[0, 0]
    size = response.shape[0]
    axis = torch.linspace(-1, 1, size)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return response[torch.hypot(xx, yy) < fov_radius].var().item()


def side_mean(image: torch.Tensor, x_sign: float) -> float:
    axis = torch.linspace(-1, 1, image.shape[-1])
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    region = (torch.hypot(xx, yy) < 0.98) & (xx * x_sign > 0.75)
    return image[0].mean(dim=0)[region].mean().item()


def test_nominal_pose_returns_the_input_unchanged(batch):
    images, fov = batch
    result = degrade(images, fov, AcquisitionPose.nominal(4))
    assert torch.equal(result.image, images)


def test_srgb_round_trip():
    values = torch.linspace(0, 1, 101)
    assert torch.allclose(linear_to_srgb(srgb_to_linear(values)), values, atol=1e-5)


@pytest.mark.parametrize("severity", SEVERITIES)
@pytest.mark.parametrize("device", DEVICES)
def test_output_is_valid_on_each_device(batch, severity, device):
    images, fov = batch
    generator = torch.Generator(device).manual_seed(1)
    pose, sensor = sample_params(severity, 4, generator=generator, device=device)
    result = degrade(images.to(device), fov, pose, sensor, generator=generator)
    assert result.image.shape == images.shape
    assert result.valid_mask.shape == (4, SIZE, SIZE)
    assert torch.isfinite(result.image).all()
    assert result.image.min() >= 0 and result.image.max() <= 1
    assert result.image.device.type == device


def test_same_seed_gives_same_output(batch):
    images, fov = batch

    def run():
        generator = torch.Generator().manual_seed(7)
        pose, sensor = sample_params("severe", 4, generator=generator)
        return degrade(images, fov, pose, sensor, generator=generator).image

    assert torch.equal(run(), run())


def test_different_seed_gives_different_output(batch):
    images, fov = batch
    outputs = []
    for seed in (7, 8):
        generator = torch.Generator().manual_seed(seed)
        pose, sensor = sample_params("severe", 4, generator=generator)
        outputs.append(degrade(images, fov, pose, sensor, generator=generator).image)
    assert not torch.equal(*outputs)


def test_batch_matches_one_by_one(batch):
    images, fov = batch
    pose, _ = sample_params("severe", 4, generator=torch.Generator().manual_seed(3))
    together = degrade(images, fov, pose, enabled=DETERMINISTIC).image
    apart = torch.cat(
        [degrade(images[[i]], fov[i], pose[i], enabled=DETERMINISTIC).image for i in range(4)]
    )
    assert torch.allclose(together, apart, atol=1e-4)


def test_defocus_grows_with_distance_error(batch):
    images, fov = batch
    sharpness = [
        laplacian_variance(degrade(images[:1], fov[0], nominal_with(delta_d_mm=d), enabled={"defocus"}).image)
        for d in (0, 2, 4, 8)
    ]
    assert sharpness == sorted(sharpness, reverse=True)
    assert sharpness[-1] < 0.5 * sharpness[0]


def test_defocus_ignores_the_sign_of_the_distance_error(batch):
    images, fov = batch
    near = degrade(images[:1], fov[0], nominal_with(delta_d_mm=-3), enabled={"defocus"}).image
    far = degrade(images[:1], fov[0], nominal_with(delta_d_mm=3), enabled={"defocus"}).image
    assert torch.equal(near, far)


def test_vignetting_darkens_with_decentration(batch):
    images, fov = batch
    levels = [
        degrade(images[:1], fov[0], nominal_with(delta_x_mm=d), enabled={"vignetting"}).image.mean().item()
        for d in (0, 1, 2, 3)
    ]
    assert levels == sorted(levels, reverse=True)
    assert levels[-1] < levels[0]


def test_vignetting_darkens_with_small_pupil(batch):
    images, fov = batch
    levels = [
        degrade(images[:1], fov[0], nominal_with(pupil_mm=p), enabled={"vignetting"}).image.mean().item()
        for p in (5, 4, 3, 2)
    ]
    assert levels == sorted(levels, reverse=True)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_crescent_appears_on_the_side_of_the_decentration(batch, sign):
    images, fov = batch
    result = degrade(images[:1], fov[0], nominal_with(delta_x_mm=2.5 * sign), enabled={"crescent"}).image
    change = result - images[:1]
    assert side_mean(change, sign) > 5 * max(side_mean(change, -sign), 1e-4)


def test_tilt_contributes_to_decentration(batch):
    images, fov = batch
    tilted = degrade(images[:1], fov[0], nominal_with(theta_x_deg=15), enabled={"crescent"}).image
    assert not torch.equal(tilted, images[:1])


def test_small_offset_within_tolerance_has_no_crescent(batch):
    images, fov = batch
    result = degrade(images[:1], fov[0], nominal_with(delta_x_mm=0.2), enabled={"crescent"}).image
    assert torch.equal(result, images[:1])


def test_pupil_crop_shrinks_the_valid_area(batch):
    images, fov = batch
    areas = [
        degrade(images[:1], fov[0], nominal_with(pupil_mm=p), enabled={"pupil_crop"}).valid_mask.sum().item()
        for p in (4, 3, 2.5, 2)
    ]
    assert areas == sorted(areas, reverse=True)
    assert areas[-1] < areas[0]


def test_blink_occludes_from_the_top_and_grows(batch):
    images, fov = batch
    masks = [
        degrade(images[:1], fov[0], nominal_with(blink=b), enabled={"blink"}).valid_mask[0]
        for b in (0, 0.2, 0.5, 0.8)
    ]
    areas = [mask.sum().item() for mask in masks]
    assert areas == sorted(areas, reverse=True)
    assert masks[2][:SIZE // 4].sum() == 0
    assert masks[2][-SIZE // 4:].sum() > 0


def test_full_blink_leaves_no_valid_retina(batch):
    images, fov = batch
    result = degrade(images[:1], fov[0], nominal_with(blink=1.2), enabled={"blink"})
    assert result.valid_mask.sum() == 0


def test_motion_blur_is_directional(batch):
    """A horizontal blur must remove more horizontal detail than vertical detail."""
    images = torch.zeros(1, 3, SIZE, SIZE)
    images[..., ::8] = 1.0
    fov = FieldOfView.centered(1, SIZE)
    pose = nominal_with(motion_speed_mm_s=15, exposure_ms=50, motion_angle_deg=0)
    horizontal = degrade(images, fov, pose, enabled={"motion"}).image
    pose = nominal_with(motion_speed_mm_s=15, exposure_ms=50, motion_angle_deg=90)
    vertical = degrade(images, fov, pose, enabled={"motion"}).image
    center = SIZE // 2
    assert horizontal[0, 0, center].std() < vertical[0, 0, center].std()


def test_noise_grows_with_gain(batch):
    images, fov = batch
    pose = AcquisitionPose.nominal(1)
    errors = []
    for shot in (0.0005, 0.002, 0.006):
        sensor = replace(SensorParams.clean(1), shot_noise=torch.tensor([shot]))
        generator = torch.Generator().manual_seed(0)
        output = degrade(images[:1], fov[0], pose, sensor, enabled={"noise"}, generator=generator).image
        errors.append((output - images[:1]).pow(2).mean().item())
    assert errors == sorted(errors)


def test_jpeg_quality_affects_the_error(batch):
    images, fov = batch
    pose = AcquisitionPose.nominal(1)
    errors = []
    for quality in (95, 50, 10):
        sensor = replace(SensorParams.clean(1), jpeg_quality=torch.tensor([float(quality)]))
        output = degrade(images[:1], fov[0], pose, sensor, enabled={"jpeg"}).image
        errors.append((output - images[:1]).abs().mean().item())
    assert errors == sorted(errors)
    assert errors[0] > 0


def test_threaded_jpeg_matches_one_image_at_a_time(batch):
    """The thread pool changes the speed of the JPEG round trip, never its result."""
    import io

    import numpy as np
    from PIL import Image

    from retdeg.model import _compress_jpeg

    images, _ = batch
    quality = torch.tensor([30.0, 0.0, 75.0, 95.0])
    threaded = _compress_jpeg(images, quality)
    assert torch.equal(threaded[1], images[1])
    for index in (0, 2, 3):
        array = (images[index].permute(1, 2, 0).clamp(0, 1) * 255).round().byte().numpy()
        buffer = io.BytesIO()
        Image.fromarray(array).save(buffer, "JPEG", quality=int(quality[index]))
        expected = np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"))
        assert torch.equal(threaded[index], torch.from_numpy(expected.copy()).permute(2, 0, 1).float() / 255)


def test_severity_levels_are_ordered(batch):
    images, fov = batch
    images = images[:2].repeat(8, 1, 1, 1)
    fov = FieldOfView.centered(16, SIZE)
    change = {}
    for severity in SEVERITIES:
        generator = torch.Generator().manual_seed(11)
        pose, sensor = sample_params(severity, 16, generator=generator)
        output = degrade(images, fov, pose, sensor, generator=generator).image
        change[severity] = (output - images).abs().mean().item()
    assert change["mild"] < change["moderate"] < change["severe"]


def test_sampler_respects_the_blink_cap():
    """A fully closed eye would carry a diagnostic label with no evidence."""
    pose, _ = sample_params("severe", 200, generator=torch.Generator().manual_seed(0), always_blink=True)
    assert pose.blink.max() <= 0.7
    assert pose.blink.min() >= 0.3


def test_sampler_accepts_one_level_per_sample():
    pose, _ = sample_params(["mild", "severe"], generator=torch.Generator().manual_seed(0))
    assert pose.pupil_mm[0] >= 4.5
    assert pose.pupil_mm[1] <= 3.5


def test_visible_fraction_matches_the_valid_mask(batch):
    """The fast estimate used for resampling must agree with what degrade really leaves."""
    images, fov = batch
    pose, _ = sample_params("severe", 32, generator=torch.Generator().manual_seed(5))
    images = images[:1].repeat(32, 1, 1, 1)
    field = FieldOfView.centered(32, SIZE)
    mask = degrade(images, field, pose, enabled={"pupil_crop", "blink"}).valid_mask
    full = degrade(images[:1], field[0], pose[0], enabled=()).valid_mask.sum()
    exact = mask.sum(dim=(-2, -1)) / full
    assert torch.allclose(visible_fraction(pose), exact, atol=0.03)


def test_visible_fraction_is_one_at_nominal_pose():
    assert visible_fraction(AcquisitionPose.nominal(3)).eq(1).all()


def truncated_copy(images: torch.Tensor, band: int) -> torch.Tensor:
    """Black out the top and bottom bands, as cameras that cut the circle do."""
    truncated = images.clone()
    truncated[..., :band, :] = 0
    truncated[..., -band:, :] = 0
    return truncated


def test_visible_fraction_uses_the_real_field(batch):
    """On a truncated image, the share is measured against what the camera captured."""
    images, _ = batch
    truncated = truncated_copy(images[:1], SIZE // 6).repeat(32, 1, 1, 1)
    field = FieldOfView.centered(32, SIZE)
    support = field_support(truncated, field)
    pose, _ = sample_params("severe", 32, generator=torch.Generator().manual_seed(5))
    mask = degrade(truncated, field, pose, enabled={"pupil_crop", "blink"}).valid_mask
    exact = mask.sum(dim=(-2, -1)) / support.sum(dim=(-2, -1))
    estimate = visible_fraction(pose, support=support, fov=field)
    assert torch.allclose(estimate, exact, atol=0.03)
    # The circle alone gives a different answer: the bands hide part of what the lid covers.
    assert (visible_fraction(pose) - exact).abs().max() > 0.03


def test_stored_bands_match_the_estimated_support(batch):
    """The support the preprocessing stores agrees with the one estimated from the image."""
    images, _ = batch
    band = SIZE // 6
    truncated = truncated_copy(images[:2], band)
    field = FieldOfView.centered(2, SIZE)
    estimated = field_support(truncated, field)
    rows = estimated.any(dim=2)
    top = rows.int().argmax(dim=1)
    bottom = SIZE - 1 - rows.flip(1).int().argmax(dim=1)
    full = torch.zeros(2, dtype=torch.long)
    stored = support_from_bands(field, SIZE, SIZE, top, bottom, full, full + SIZE - 1)
    assert (stored ^ estimated).float().mean() < 0.005


def test_degrade_uses_the_given_support(batch):
    """A stored support replaces the estimate, also on a black image that has no content."""
    images, _ = batch
    black = torch.zeros_like(images[:1])
    field = FieldOfView.centered(1, SIZE)
    half = torch.tensor([SIZE // 2])
    zero = torch.tensor([0])
    support = support_from_bands(field, SIZE, SIZE, zero, half, zero, zero + SIZE - 1)
    pose = nominal_with(pupil_mm=torch.tensor([2.0]))
    mask = degrade(black, field, pose, enabled={"pupil_crop"}, support=support).valid_mask
    assert mask[0, SIZE // 2 + 10 :].sum() == 0
    assert mask[0, : SIZE // 2].sum() > 0
    with pytest.raises(ValueError):
        degrade(black, field, pose, support=support[:, :-1])


def test_training_threshold_is_enforced():
    pose, _ = sample_params(
        "severe",
        100,
        generator=torch.Generator().manual_seed(0),
        min_visible_fraction=TRAINING_MIN_VISIBLE_FRACTION,
    )
    assert visible_fraction(pose).min() >= TRAINING_MIN_VISIBLE_FRACTION


def test_training_threshold_holds_on_truncated_fields(batch):
    images, _ = batch
    truncated = truncated_copy(images[:1], SIZE // 6).repeat(64, 1, 1, 1)
    field = FieldOfView.centered(64, SIZE)
    support = field_support(truncated, field)
    pose, _ = sample_params(
        "severe",
        64,
        generator=torch.Generator().manual_seed(2),
        always_blink=True,
        min_visible_fraction=TRAINING_MIN_VISIBLE_FRACTION,
        support=support,
        fov=field,
    )
    measured = degrade(truncated, field, pose, enabled={"pupil_crop", "blink"}).valid_mask.sum(dim=(-2, -1))
    assert (measured / support.sum(dim=(-2, -1))).min() >= TRAINING_MIN_VISIBLE_FRACTION - 0.03


def test_truncation_changes_only_pupil_and_blink_below_the_threshold():
    """Rejection would redraw everything; truncation keeps every other parameter."""
    levels = ["mild", "moderate", "severe"] * 40
    free, _ = sample_params(levels, generator=torch.Generator().manual_seed(9), always_blink=True)
    kept, truncated = truncate_to_visible(
        free, levels, TRAINING_MIN_VISIBLE_FRACTION, generator=torch.Generator().manual_seed(1)
    )
    assert truncated.any() and not truncated.all()
    for name in ("delta_x_mm", "delta_y_mm", "delta_d_mm", "theta_x_deg", "motion_speed_mm_s", "exposure_ms"):
        assert torch.equal(getattr(kept, name), getattr(free, name))
    for name in ("pupil_mm", "blink"):
        assert torch.equal(getattr(kept, name)[~truncated], getattr(free, name)[~truncated])
    # Truncated values stay inside the level ranges, except where the range cannot meet it.
    severe = torch.tensor([level == "severe" for level in levels])
    assert kept.pupil_mm[severe].max() <= 3.5
    assert kept.blink[severe].max() <= 0.7
    assert visible_fraction(kept).min() >= TRAINING_MIN_VISIBLE_FRACTION


def test_evaluation_keeps_the_full_range():
    pose, _ = sample_params("severe", 300, generator=torch.Generator().manual_seed(0))
    assert visible_fraction(pose).min() < TRAINING_MIN_VISIBLE_FRACTION


def test_truncated_draws_land_uniformly_in_the_target_range():
    """Truncated draws are spread over 60-80% visible retina, not piled at the threshold."""
    levels = ["severe"] * 400
    free, _ = sample_params(levels, generator=torch.Generator().manual_seed(3))
    kept, truncated = truncate_to_visible(
        free, levels, TRAINING_MIN_VISIBLE_FRACTION, generator=torch.Generator().manual_seed(4)
    )
    low, high = TRAINING_TRUNCATION_TARGET
    visible = visible_fraction(kept)[truncated]
    assert truncated.sum() > 100
    assert visible.min() >= low
    assert visible.max() <= high + 0.01
    # Roughly uniform: each half of the range holds a fair share.
    middle = (low + high) / 2
    assert 0.35 < (visible < middle).float().mean() < 0.65


def test_impossible_threshold_fails_loudly():
    with pytest.raises(ValueError):
        sample_params("severe", 1, generator=torch.Generator().manual_seed(0), min_visible_fraction=1.1)


def test_truncated_bands_stay_black(batch):
    """Degradations must not paint over the bands that the camera cuts from the circle."""
    images, fov = batch
    band = SIZE // 8
    truncated = truncated_copy(images[:1], band)
    generator = torch.Generator().manual_seed(4)
    families = set(ALL_FAMILIES) - {"jpeg"}
    for severity in SEVERITIES:
        pose, sensor = sample_params(severity, 1, generator=generator)
        result = degrade(truncated, fov[0], pose, sensor, enabled=families, generator=generator)
        assert result.image[..., :band, :].abs().max() == 0
        assert result.image[..., -band:, :].abs().max() == 0
        assert not result.valid_mask[..., :band, :].any()


def test_excluded_family_has_no_effect(batch):
    """Extension B trains without defocus: excluding it must remove all of its effect."""
    images, fov = batch
    pose = nominal_with(delta_d_mm=6)
    families = set(ALL_FAMILIES) - {"defocus", "vignetting", "illumination", "reflex"}
    assert torch.equal(degrade(images[:1], fov[0], pose, enabled=families).image, images[:1])


def test_unknown_family_is_rejected(batch):
    images, fov = batch
    with pytest.raises(ValueError):
        degrade(images[:1], fov[0], AcquisitionPose.nominal(1), enabled={"glare"})


def test_size_mismatch_is_rejected(batch):
    images, fov = batch
    with pytest.raises(ValueError):
        degrade(images, fov, AcquisitionPose.nominal(1))


def test_lesion_visibility_drops_when_occluded(batch):
    images, fov = batch
    lesion = torch.zeros(1, SIZE, SIZE, dtype=torch.bool)
    lesion[0, 10:30, 50:80] = True
    open_eye = degrade(images[:1], fov[0], nominal_with(blink=0), enabled={"blink"}).valid_mask
    closed = degrade(images[:1], fov[0], nominal_with(blink=0.6), enabled={"blink"}).valid_mask
    assert lesion_visibility(lesion, closed)[0] < lesion_visibility(lesion, open_eye)[0]
