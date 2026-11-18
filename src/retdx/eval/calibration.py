"""Temperature scaling.

One temperature T, common to every member, is applied to each member's logits and fitted on
the ensemble's prediction (mean of the members' probabilities) on calib_T. Calibrating after
aggregation works better (Rahaman and Thiery, 2021), and a common T keeps the mutual
information coherent across members.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-7


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def ensemble_probability(member_logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Mean over members (axis 0) of sigmoid(logit / T); accepts (N,) for a single model."""
    logits = np.atleast_2d(np.asarray(member_logits, dtype=float))
    return sigmoid(logits / temperature).mean(axis=0)


def binary_nll(labels, probabilities) -> float:
    p = np.clip(np.asarray(probabilities, dtype=float), _EPS, 1 - _EPS)
    y = np.asarray(labels, dtype=float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit_temperature(member_logits: np.ndarray, labels, bounds: tuple[float, float] = (0.05, 20.0), steps: int = 200) -> float:
    """T minimising the NLL of the ensemble probability, by golden-section search on log T."""
    low, high = np.log(bounds[0]), np.log(bounds[1])
    ratio = (np.sqrt(5) - 1) / 2

    def loss(log_t: float) -> float:
        return binary_nll(labels, ensemble_probability(member_logits, float(np.exp(log_t))))

    a, b = low, high
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = loss(c), loss(d)
    for _ in range(steps):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = loss(d)
        if b - a < 1e-6:
            break
    return float(np.exp((a + b) / 2))
