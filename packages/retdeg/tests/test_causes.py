"""Per-cause sampling (calibrated.yaml, pose_stress.yaml) and the opacity and exposure causes."""

from dataclasses import replace

import pytest
import torch

from retdeg import TRAINING_MIN_VISIBLE_FRACTION, FieldOfView, SensorParams, degrade, load_config, sample_params, visible_fraction
from retdeg.model import srgb_to_linear
from retdeg.params import AcquisitionPose
from retdeg.sampling import CAUSES
from retdeg.synthetic import synthetic_fundus

SIZE = 128


def active_causes(pose, sensor, nominal_pupil=7.0) -> torch.Tensor:
    """(n, 7) boolean matrix of which causes changed their parameters, in CAUSES order."""
    columns = {
        "pose": (pose.delta_x_mm != 0) | (pose.delta_y_mm != 0) | (pose.delta_d_mm != 0) | (pose.theta_x_deg != 0) | (pose.theta_y_deg != 0),
        "pupil": pose.pupil_mm != nominal_pupil,
        "blink": pose.blink > 0,
        "motion": pose.motion_speed_mm_s > 0,
        "focus": pose.focus_error_mm != 0,
        "exposure": sensor.exposure_gain != 1,
        "opacity": pose.opacity > 0,
    }
    return torch.stack([columns[name] for name in CAUSES], dim=1)


@pytest.mark.parametrize("level", ["mild", "moderate", "severe"])
def test_one_to_three_causes_per_image(level):
    config = load_config("calibrated")
    pose, sensor = sample_params(level, 2000, generator=torch.Generator().manual_seed(0), config=config)
    counts = active_causes(pose, sensor).sum(dim=1)
    assert counts.min() >= 1
    assert counts.max() <= len(config["severity"][level]["n_causes"])
    shares = torch.bincount(counts, minlength=4)[1:].float() / len(counts)
    expected = torch.tensor(config["severity"][level]["n_causes"] + [0.0] * (3 - len(config["severity"][level]["n_causes"])))
    assert torch.allclose(shares, expected / expected.sum(), atol=0.04)


def test_forced_cause_is_the_only_one():
    config = load_config("calibrated")
    for cause in CAUSES:
        pose, sensor = sample_params("severe", 50, generator=torch.Generator().manual_seed(1), config=config, causes=[cause])
        mask = active_causes(pose, sensor)
        assert mask[:, CAUSES.index(cause)].all(), cause
        assert not mask[:, [i for i, name in enumerate(CAUSES) if name != cause]].any(), cause


def test_pose_cause_moves_offset_tilt_and_distance_together():
    """A pose error is one cause: its offset, tilt and distance are drawn together."""
    config = load_config("calibrated")
    pose, _ = sample_params("severe", 200, generator=torch.Generator().manual_seed(2), config=config, causes=["pose"])
    assert (torch.hypot(pose.delta_x_mm, pose.delta_y_mm) >= 1.5 - 1e-6).all()
    assert (torch.hypot(pose.theta_x_deg, pose.theta_y_deg) >= 4.0 - 1e-6).all()
    assert (pose.delta_d_mm.abs() >= 1.5 - 1e-6).all()


def test_pose_stress_uses_only_pose_and_pupil():
    config = load_config("pose_stress")
    pose, sensor = sample_params("severe", 500, generator=torch.Generator().manual_seed(3), config=config)
    mask = active_causes(pose, sensor)
    others = [i for i, name in enumerate(CAUSES) if name not in ("pose", "pupil")]
    assert not mask[:, others].any()
    assert mask[:, CAUSES.index("pose")].any() and mask[:, CAUSES.index("pupil")].any()


def test_training_threshold_holds_with_causes():
    config = load_config("calibrated")
    pose, _ = sample_params(
        "severe", 400, generator=torch.Generator().manual_seed(4), config=config,
        min_visible_fraction=TRAINING_MIN_VISIBLE_FRACTION,
    )
    assert visible_fraction(pose, config).min() >= TRAINING_MIN_VISIBLE_FRACTION


@pytest.fixture(scope="module")
def batch():
    images, _ = synthetic_fundus(2, SIZE, torch.Generator().manual_seed(0))
    return images, FieldOfView.centered(2, SIZE)


def test_opacity_desaturates_and_lowers_contrast(batch):
    images, fov = batch
    pose = replace(AcquisitionPose.nominal(2), opacity=torch.tensor([0.0, 0.9]))
    out = degrade(images, fov, pose, enabled={"opacity"}, config=load_config("calibrated")).image
    inner = torch.hypot(*torch.meshgrid(torch.arange(SIZE) - SIZE / 2, torch.arange(SIZE) - SIZE / 2, indexing="ij")) < SIZE * 0.4
    saturation = lambda im: (im.max(0).values - im.min(0).values)[inner].mean()  # noqa: E731
    contrast = lambda im: srgb_to_linear(im)[1][inner].std()  # noqa: E731
    assert torch.equal(out[0], images[0])
    assert saturation(out[1]) < 0.7 * saturation(images[1])
    assert contrast(out[1]) < 0.7 * contrast(images[1])


def test_exposure_gain_darkens(batch):
    images, fov = batch
    sensor = replace(SensorParams.clean(2), exposure_gain=torch.tensor([1.0, 0.3]))
    out = degrade(images, fov, AcquisitionPose.nominal(2), sensor, enabled={"exposure"}).image
    assert torch.allclose(out[0], images[0], atol=1e-5)
    assert out[1].mean() < 0.75 * images[1].mean()


def test_underexposure_amplifies_sensor_noise(batch):
    """Exposure and noise are coupled: the same sensor gives more relative noise when dark."""
    images, fov = batch
    pair = images[:1].repeat(2, 1, 1, 1)
    fov2 = FieldOfView.centered(2, SIZE)
    sensor = SensorParams(
        shot_noise=torch.tensor([0.001, 0.001]), read_noise=torch.tensor([0.004, 0.004]),
        jpeg_quality=torch.zeros(2), exposure_gain=torch.tensor([1.0, 0.25]),
    )
    noisy = degrade(pair, fov2, AcquisitionPose.nominal(2), sensor, enabled={"exposure", "noise"},
                    generator=torch.Generator().manual_seed(0)).image
    clean = degrade(pair, fov2, AcquisitionPose.nominal(2), replace(sensor, shot_noise=torch.zeros(2), read_noise=torch.zeros(2)),
                    enabled={"exposure", "noise"}).image
    inner = torch.hypot(*torch.meshgrid(torch.arange(SIZE) - SIZE / 2, torch.arange(SIZE) - SIZE / 2, indexing="ij")) < SIZE * 0.4
    relative = [((srgb_to_linear(noisy[i]) - srgb_to_linear(clean[i]))[:, inner].std() / srgb_to_linear(clean[i])[:, inner].mean()) for i in range(2)]
    assert relative[1] > 2 * relative[0]


def test_lid_darkens_away_from_its_margin(batch):
    images, fov = batch
    config = load_config("calibrated")
    pose = replace(AcquisitionPose.nominal(1), blink=torch.tensor([0.6]))
    out = degrade(images[:1], fov[0], pose, enabled={"blink"}, config=config).image[0]
    column = out[:, :, SIZE // 2].mean(0)
    edge_row = int((0.6 * 2 - 1 + 1) / 2 * SIZE)  # lid margin at the centre column (no curvature at x=0)
    near, far = column[edge_row - 8], column[edge_row - 40]
    assert near > far


def _noise_only(images, sensor, config):
    fov = FieldOfView.centered(len(images), images.shape[-1])
    noisy = degrade(images, fov, AcquisitionPose.nominal(len(images)), sensor, enabled={"exposure", "noise"},
                    generator=torch.Generator().manual_seed(0), config=config).image
    clean = degrade(images, fov, AcquisitionPose.nominal(len(images)),
                    replace(sensor, shot_noise=torch.zeros(len(images)), read_noise=torch.zeros(len(images))),
                    enabled={"exposure", "noise"}, config=config).image
    return srgb_to_linear(noisy) - srgb_to_linear(clean)


def test_camera_noise_is_mostly_luminance_and_grainy():
    """Sensor noise: chroma at most ~30% of luminance, and grain over a pixel at the training size."""
    flat = torch.full((1, 3, 512, 512), 0.5)
    sensor = SensorParams(shot_noise=torch.tensor([0.0]), read_noise=torch.tensor([0.02]),
                          jpeg_quality=torch.zeros(1), exposure_gain=torch.ones(1))
    delta = _noise_only(flat, sensor, load_config("calibrated"))[0][:, 40:-40, 40:-40]
    luminance = delta.mean(0)
    chroma = delta - luminance
    assert chroma.std() / luminance.std() < 0.35
    lag = (luminance[:, 1:] * luminance[:, :-1]).mean() / luminance.var()
    assert lag > 0.3
    white = _noise_only(flat, sensor, load_config("default"))[0][:, 40:-40, 40:-40].mean(0)
    assert (white[:, 1:] * white[:, :-1]).mean() / white.var() < 0.1


def test_noise_keeps_the_random_stream():
    """The grid's later draws must not shift when the noise model changes."""
    flat = torch.full((1, 3, 64, 64), 0.5)
    sensor = SensorParams(shot_noise=torch.tensor([0.001]), read_noise=torch.tensor([0.01]),
                          jpeg_quality=torch.zeros(1), exposure_gain=torch.ones(1))
    states = []
    for name in ("default", "calibrated"):
        generator = torch.Generator().manual_seed(7)
        degrade(flat, FieldOfView.centered(1, 64), AcquisitionPose.nominal(1), sensor, enabled={"noise"},
                generator=generator, config=load_config(name))
        states.append(torch.rand(3, generator=generator))
    assert torch.equal(states[0], states[1])


def test_noise_amplification_is_capped():
    flat = torch.full((2, 3, 128, 128), 1.0)
    config = load_config("calibrated")
    sensor = SensorParams(shot_noise=torch.zeros(2), read_noise=torch.tensor([0.003, 0.003]),
                          jpeg_quality=torch.zeros(2), exposure_gain=torch.tensor([0.25, 0.05]))
    delta = _noise_only(flat, sensor, config)
    # Both gains are at or beyond the 4x cap, so both get the same noise amplitude.
    assert torch.allclose(delta[0].std(), delta[1].std(), rtol=0.1)


def test_numbers_read_as_text_are_refused(tmp_path):
    """PyYAML reads 4e-05 as a string; loading must fail at start-up, not later."""
    text = tmp_path / "bad.yaml"
    text.write_text("model:\n  noise: {sigma_px: 0.85}\nseverity:\n  mild:\n    causes:\n      exposure: {weight: 1.0, shot_noise: [4e-05, 0.0002]}\n")
    with pytest.raises(ValueError, match="written as text"):
        load_config(str(text))
    for name in ("default", "calibrated", "pose_stress"):
        load_config(name)
