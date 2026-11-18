"""Uncertainty of an ensemble (or of MC-dropout samples) for a binary prediction.

total = H(mean p); aleatoric = mean over members of H(p_m); epistemic = total - aleatoric,
the mutual information between the prediction and the model (in nats).
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


def binary_entropy(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def decompose(member_probabilities: np.ndarray) -> dict[str, np.ndarray]:
    """`member_probabilities` is (M, N): members (or MC samples) by images."""
    probs = np.atleast_2d(np.asarray(member_probabilities, dtype=float))
    mean = probs.mean(axis=0)
    total = binary_entropy(mean)
    aleatoric = binary_entropy(probs).mean(axis=0)
    return {"mean": mean, "total": total, "aleatoric": aleatoric, "epistemic": np.clip(total - aleatoric, 0, None)}
