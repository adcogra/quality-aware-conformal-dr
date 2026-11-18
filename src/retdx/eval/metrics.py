"""Probability metrics, overall and by quality stratum."""

from __future__ import annotations

import numpy as np

from retdx.eval.calibration import binary_nll
from retdx.metrics.classification import expected_calibration_error, roc_auc


def brier(labels, probabilities) -> float:
    y = np.asarray(labels, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    return float(((p - y) ** 2).mean())


def aurc(labels, probabilities) -> float:
    """Area under the risk-coverage curve, with confidence max(p, 1 - p) and 0-1 risk at 0.5.

    Images are accepted from the most to the least confident; the risk at each coverage is the
    error rate of the accepted ones; AURC is the mean of those risks (lower is better).
    """
    y = np.asarray(labels, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    confidence = np.maximum(p, 1 - p)
    errors = ((p >= 0.5).astype(float) != y).astype(float)
    order = np.argsort(-confidence, kind="mergesort")
    cumulative = np.cumsum(errors[order]) / np.arange(1, len(y) + 1)
    return float(cumulative.mean())


METRICS = {
    "auc": lambda y, p: roc_auc(y, p),
    "ece": lambda y, p: expected_calibration_error(y, p, bins=15),
    "brier": brier,
    "nll": binary_nll,
    "aurc": aurc,
}


def evaluate(labels, probabilities, strata=None) -> dict[str, dict[str, float]]:
    """Every metric overall and, if `strata` is given, per stratum (with its size and positives)."""
    y = np.asarray(labels, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    groups = {"all": np.ones(len(y), dtype=bool)}
    if strata is not None:
        strata = np.asarray(strata, dtype=object)
        for value in sorted({s for s in strata if s is not None and s == s}, key=str):
            groups[str(value)] = strata == value
    out = {}
    for name, mask in groups.items():
        out[name] = {"n": int(mask.sum()), "positives": int(y[mask].sum())}
        out[name] |= {metric: fn(y[mask], p[mask]) if mask.any() else float("nan") for metric, fn in METRICS.items()}
    return out
