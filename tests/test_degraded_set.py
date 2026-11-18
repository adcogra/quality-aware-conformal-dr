"""The degraded evaluation set is deterministic, per image, and checked by hash."""

import csv

import numpy as np
import pytest
from PIL import Image

from retdx.eval.degraded_set import MANIFEST, build_degraded_set, image_seed


def fundus(path, size=128, shade=0):
    yy, xx = np.mgrid[:size, :size]
    disc = (xx - size / 2) ** 2 + (yy - size / 2) ** 2 < (size / 2 - 2) ** 2
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    rgb[disc] = (170 + shade, 90, 40)
    rgb[(xx - 0.7 * size) ** 2 + (yy - size / 2) ** 2 < 36] = (240, 220, 150)
    Image.fromarray(rgb).save(path)
    return path


def test_seed_depends_on_image_level_and_global_seed():
    assert image_seed("1_left", "mild", 7) == image_seed("1_left", "mild", 7)
    seeds = {image_seed(i, lv, g) for i in ("1_left", "1_right") for lv in ("mild", "severe") for g in (7, 8)}
    assert len(seeds) == 8


def test_same_request_gives_identical_files_regardless_of_order(tmp_path):
    paths = [fundus(tmp_path / f"{k}.png", shade=10 * k) for k in range(3)]
    names = ["a_left", "b_left", "c_right"]
    _, hash_one = build_degraded_set(names, paths, ("mild", "severe"), tmp_path / "one", 11, 128, "cpu")
    # Another order of the images: each image keeps its own degradation.
    _, _ = build_degraded_set(names[::-1], paths[::-1], ("mild", "severe"), tmp_path / "two", 11, 128, "cpu")
    def rows(d):
        with open(d / MANIFEST, newline="", encoding="utf-8") as handle:
            return {(r["image"], r["level"]): r["sha256"] for r in csv.DictReader(handle)}
    assert rows(tmp_path / "one") == rows(tmp_path / "two")
    # Reuse checks every file against its hash.
    _, hash_again = build_degraded_set(names, paths, ("mild", "severe"), tmp_path / "one", 11, 128, "cpu")
    assert hash_again == hash_one
    (tmp_path / "one" / "mild" / "a_left.png").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        build_degraded_set(names, paths, ("mild", "severe"), tmp_path / "one", 11, 128, "cpu")


def test_other_global_seed_is_refused_in_the_same_directory(tmp_path):
    paths = [fundus(tmp_path / "x.png")]
    build_degraded_set(["x_left"], paths, ("mild",), tmp_path / "set", 1, 128, "cpu")
    with pytest.raises(ValueError):
        build_degraded_set(["x_left"], paths, ("mild",), tmp_path / "set", 2, 128, "cpu")


def test_pose_stress_set_records_the_pose_and_the_calibrated_manifest_keeps_its_format(tmp_path):
    from retdx.eval.degraded_set import FIELDS, POSE_FIELDS

    paths = [fundus(tmp_path / "x.png")]
    build_degraded_set(["x_left"], paths, ("mild", "severe"), tmp_path / "pose", 3, 128, "cpu", config="pose_stress", record_pose=True)
    with open(tmp_path / "pose" / MANIFEST, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == FIELDS + POSE_FIELDS and len(rows) == 2
    assert all(float(row["pupil_mm"]) > 0 for row in rows)
    build_degraded_set(["x_left"], paths, ("mild",), tmp_path / "plain", 3, 128, "cpu")
    with open(tmp_path / "plain" / MANIFEST, newline="", encoding="utf-8") as handle:
        assert list(next(csv.DictReader(handle))) == FIELDS
