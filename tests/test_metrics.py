"""Tests for the classification metrics."""

import math

import numpy as np
import pytest

from retdx.metrics.classification import expected_calibration_error, roc_auc


def test_auc_known_values():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    # One positive ranked above one of two negatives.
    assert roc_auc([0, 0, 1], [0.1, 0.7, 0.5]) == pytest.approx(0.5)


def test_auc_matches_pairwise_definition():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 300)
    scores = np.round(rng.random(300), 2)  # ties included
    pos, neg = scores[labels == 1], scores[labels == 0]
    pairwise = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert roc_auc(labels, scores) == pytest.approx(pairwise)


def test_auc_single_class_is_nan():
    assert math.isnan(roc_auc([1, 1, 1], [0.1, 0.2, 0.3]))


def test_ece():
    assert expected_calibration_error([0, 1], [0.0, 1.0]) == 0.0
    assert expected_calibration_error([0, 0, 0, 0], [0.9, 0.9, 0.9, 0.9]) == pytest.approx(0.9)


def test_ece_uses_equal_mass_bins():
    rng = np.random.default_rng(0)
    probabilities = np.concatenate([rng.uniform(0, 0.05, 900), rng.uniform(0.9, 1.0, 100)])
    labels = (rng.random(1000) < probabilities).astype(int)
    assert 0 <= expected_calibration_error(labels, probabilities, bins=10) < 0.05
    # A uniformly overconfident model is off by the same amount in every bin.
    assert expected_calibration_error(np.zeros(100), np.full(100, 0.3), bins=15) == pytest.approx(0.3)
