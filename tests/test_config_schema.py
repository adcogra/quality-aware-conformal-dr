"""Tests for the training configuration schema."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from retdx.engine.config_schema import validate_train_config

CONFIGS = str(Path(__file__).resolve().parents[1] / "configs")


def compose_train(overrides: list[str]):
    with initialize_config_dir(config_dir=CONFIGS, version_base=None):
        return compose(config_name="train", overrides=overrides)


def test_shipped_configs_are_valid():
    for overrides in ([], ["regime=c"], ["machine=example", "regime=b"]):
        validate_train_config(compose_train(overrides))


def test_number_written_as_text_is_refused():
    with pytest.raises(ValueError, match="written as text"):
        validate_train_config(compose_train(["lr='4e-05'"]))


def test_wrong_type_is_refused():
    with pytest.raises(ValueError, match="schema"):
        validate_train_config(compose_train(["epochs=twelve"]))
    with pytest.raises(ValueError, match="regime"):
        validate_train_config(compose_train(["regime=d"]))


def test_seeds_are_preregistered():
    cfg = compose_train([])
    assert list(cfg.ensemble_seeds) == [20261107, 31415926, 27182818, 16180339, 14142135]
    with pytest.raises(ValueError, match="member"):
        validate_train_config(compose_train(["member=5"]))
    with pytest.raises(ValueError, match="distinct"):
        validate_train_config(compose_train(["ensemble_seeds=[1,1,2,3,4]"]))
