"""The pre-registered lr decision rule."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("lr_decision", Path(__file__).resolve().parents[1] / "scripts" / "lr_decision.py")
lr_decision = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lr_decision)


def test_clear_winner_is_chosen():
    assert lr_decision.decide({"5e-5": 0.940, "1e-4": 0.945, "2e-4": 0.950}) == "2e-4"


def test_small_gain_keeps_the_default():
    assert lr_decision.decide({"5e-5": 0.9465, "1e-4": 0.945, "2e-4": 0.940}) == "1e-4"


def test_default_wins_when_best():
    assert lr_decision.decide({"5e-5": 0.940, "1e-4": 0.945, "2e-4": 0.944}) == "1e-4"


def test_gain_exactly_at_the_margin_changes_the_lr():
    assert lr_decision.decide({"5e-5": 0.947, "1e-4": 0.945, "2e-4": 0.940}) == "5e-5"
