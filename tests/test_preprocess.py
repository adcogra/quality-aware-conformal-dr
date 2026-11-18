"""Tests for field-of-view estimation and cropping."""

import numpy as np
import pytest
from PIL import Image

from retdx.data.preprocess import crop_to_fov, estimate_fov, field_mask, output_field, preprocess_file


def disc(height=400, width=600, cx=310.0, cy=195.0, radius=170.0, level=120.0) -> np.ndarray:
    yy, xx = np.mgrid[:height, :width]
    return np.where(np.hypot(xx - cx, yy - cy) <= radius, level, 0.0)


def test_full_circle_is_recovered():
    fov = estimate_fov(disc())
    assert fov.status == "circle"
    assert fov.cx == pytest.approx(310, abs=1.5)
    assert fov.cy == pytest.approx(195, abs=1.5)
    assert fov.radius == pytest.approx(170, abs=1.5)


def test_truncated_circle_keeps_true_radius():
    """Cameras often cut the top and bottom of the circle."""
    fov = estimate_fov(disc(height=300, cx=300, cy=150, radius=200))
    assert fov.status == "circle"
    assert fov.radius == pytest.approx(200, abs=2.5)
    assert fov.cy == pytest.approx(150, abs=2.5)


def test_black_image_falls_back_without_failing():
    fov = estimate_fov(np.zeros((400, 600)))
    assert fov.status == "fallback_full"
    assert fov.radius == 200


def test_very_dark_image_with_partial_signal_is_flagged():
    gray = np.zeros((400, 600))
    gray[150:250, 250:350] = 60
    assert estimate_fov(gray).status != "circle"


def test_crop_centres_the_circle_and_pads_black():
    array = np.repeat(disc(height=300, cx=300, cy=150, radius=200)[..., None], 3, axis=2).astype(np.uint8)
    image = Image.fromarray(array)
    output = np.asarray(crop_to_fov(image, estimate_fov(array[..., 0].astype(float)), 256))
    assert output.shape == (256, 256, 3)
    assert output[128, 128, 0] > 100
    assert output[0, 0, 0] < 10
    # The truncated top and bottom become black padding, not stretched content.
    assert output[2, 128, 0] < 10
    assert output[128, 3, 0] > 100


def test_output_field_marks_the_bands_the_camera_cut():
    # Circle of radius 200 centred in a 300-row image: rows outside 0..299 are cut.
    gray = disc(height=300, cx=300, cy=150, radius=200)
    field = output_field(gray, estimate_fov(gray), 256)
    assert (field.field_cx, field.field_cy, field.field_radius) == (127.5, 127.5, 128)
    # 300 of 400 rows of the circle survive: 256 * 50 / 400 = 32 output rows cut on each side.
    assert field.field_top == pytest.approx(32, abs=1)
    assert field.field_bottom == pytest.approx(223, abs=1)
    assert (field.field_left, field.field_right) == (0, 255)
    mask = field_mask(256, field.field_top, field.field_bottom, field.field_left, field.field_right)
    assert field.field_fraction == pytest.approx(mask.sum() / field_mask(256, 0, 255, 0, 255).sum())
    assert 0.8 < field.field_fraction < 0.95


def test_output_field_of_a_full_circle_is_the_whole_disc():
    gray = disc()
    field = output_field(gray, estimate_fov(gray), 256)
    assert field.field_fraction == pytest.approx(1, abs=0.01)


def test_output_field_matches_the_written_image(tmp_path):
    source = tmp_path / "eye.png"
    array = disc(height=300, cx=300, cy=150, radius=200)
    Image.fromarray(np.repeat(array[..., None], 3, axis=2).astype(np.uint8)).save(source)
    record = preprocess_file(source, tmp_path / "eye.jpeg", 256)
    with Image.open(tmp_path / "eye.jpeg") as written:
        gray = np.asarray(written.convert("L")).astype(float)
    mask = field_mask(256, record["field_top"], record["field_bottom"], record["field_left"], record["field_right"])
    # Bright inside the field, black in the cut bands, allowing a few pixels of interpolation.
    yy, xx = np.mgrid[:256, :256]
    interior = (np.hypot(xx - 127.5, yy - 127.5) < 124) & (yy >= record["field_top"] + 2) & (yy <= record["field_bottom"] - 2)
    assert gray[mask & interior].min() > 100
    assert gray[: record["field_top"] - 1].max() < 20
    assert gray[record["field_bottom"] + 2 :].max() < 20


def test_corrupt_file_is_recorded_not_raised(tmp_path):
    source = tmp_path / "corrupt.jpeg"
    source.write_bytes(b"not an image")
    record = preprocess_file(source, tmp_path / "out.jpeg", 224)
    assert record["status"] == "error"
    assert record["error"]
    assert not (tmp_path / "out.jpeg").exists()


def test_preprocess_file_writes_requested_size(tmp_path):
    source = tmp_path / "eye.png"
    Image.fromarray(np.repeat(disc()[..., None], 3, axis=2).astype(np.uint8)).save(source)
    record = preprocess_file(source, tmp_path / "out" / "eye.jpeg", 224)
    assert record["status"] == "circle"
    with Image.open(tmp_path / "out" / "eye.jpeg") as written:
        assert written.size == (224, 224)
