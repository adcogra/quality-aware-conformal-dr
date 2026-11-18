"""Tests for the _SUCCESS marker."""

import json

from retdx.engine.success import MARKER, config_sha256, is_successful, successful_runs, write_success


def test_marker_round_trip_and_filter(tmp_path, monkeypatch):
    monkeypatch.setenv("RETDX_RUN_ID", "20261110_120000_abcdef12_test_1")
    good, failed, other = tmp_path / "good", tmp_path / "failed", tmp_path / "other"
    failed.mkdir()
    write_success(good, commit="a" * 40, image="retdx:x", config={"b": 1, "a": 2}, manifest_sha256="m1")
    write_success(other, commit="a" * 40, image="retdx:x", config={"a": 2}, manifest_sha256="m2")
    content = json.loads((good / MARKER).read_text())
    assert content["run_id"] == "20261110_120000_abcdef12_test_1"
    assert not (good / f"{MARKER}.partial").exists()
    assert successful_runs([good, failed, other]) == [good, other]
    assert successful_runs([good, failed, other], manifest_sha256="m1") == [good]


def test_incomplete_or_corrupt_marker_does_not_count(tmp_path):
    (tmp_path / MARKER).write_text("{not json")
    assert not is_successful(tmp_path)
    (tmp_path / MARKER).write_text(json.dumps({"run_id": "x"}))
    assert not is_successful(tmp_path)


def test_config_hash_ignores_key_order():
    assert config_sha256({"a": 1, "b": {"c": 2}}) == config_sha256({"b": {"c": 2}, "a": 1})


def test_extra_fields_are_added_but_cannot_replace_required_ones(tmp_path):
    import json

    import pytest

    path = write_success(tmp_path, commit="a" * 40, image="retdx:x", config={}, manifest_sha256="m",
                         extra={"degraded_set_sha256": "d"})
    assert json.loads(path.read_text())["degraded_set_sha256"] == "d"
    assert is_successful(tmp_path, "m")
    with pytest.raises(ValueError):
        write_success(tmp_path, commit="a" * 40, image="retdx:x", config={}, manifest_sha256="m", extra={"commit": "b"})
