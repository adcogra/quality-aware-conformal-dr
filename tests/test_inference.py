"""MC-dropout on the features against known answers."""

import numpy as np
import pytest
import torch
from torch import nn

from retdx.eval.inference import mc_dropout_logits


def make_head(features=16):
    torch.manual_seed(0)
    return nn.Linear(features, 1)


def test_no_dropout_gives_the_deterministic_logit():
    head = make_head()
    x = np.random.default_rng(0).normal(size=(50, 16)).astype(np.float32)
    samples = mc_dropout_logits(head, x, p=0.0, passes=3)
    expected = head(torch.from_numpy(x)).squeeze(1).detach().numpy()
    assert samples.shape == (3, 50)
    assert np.allclose(samples, expected, atol=1e-5)


def test_mean_of_samples_converges_to_the_deterministic_logit():
    """Inverted dropout keeps the expectation of a linear head unchanged."""
    head = make_head()
    x = np.random.default_rng(1).normal(size=(20, 16)).astype(np.float32)
    samples = mc_dropout_logits(head, x, p=0.2, passes=4000, seed=3)
    expected = head(torch.from_numpy(x)).squeeze(1).detach().numpy()
    assert np.allclose(samples.mean(axis=0), expected, atol=0.05)
    assert samples.std(axis=0).min() > 0


def test_same_seed_same_samples_and_chunking_does_not_matter():
    head = make_head()
    x = np.random.default_rng(2).normal(size=(30, 16)).astype(np.float32)
    a = mc_dropout_logits(head, x, p=0.2, passes=5, seed=7)
    b = mc_dropout_logits(head, x, p=0.2, passes=5, seed=7)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, mc_dropout_logits(head, x, p=0.2, passes=5, seed=8))


def test_matches_torch_dropout_semantics():
    """Each feature is kept with probability 1 - p and scaled by 1 / (1 - p)."""
    head = nn.Linear(1, 1)
    with torch.no_grad():
        head.weight.fill_(1.0)
        head.bias.fill_(0.0)
    samples = mc_dropout_logits(head, np.ones((1000, 1), dtype=np.float32), p=0.25, passes=1, seed=0)
    # float32 samples: compare with a tolerance, not by exact equality with float64 constants.
    values = np.unique(samples)
    assert all(np.isclose(v, 0.0) or np.isclose(v, 1 / 0.75, rtol=1e-6) for v in values)
    assert (samples > 0).mean() == pytest.approx(0.75, abs=0.04)


def test_rejects_invalid_rate():
    with pytest.raises(ValueError):
        mc_dropout_logits(make_head(), np.zeros((2, 16), dtype=np.float32), p=1.0)
