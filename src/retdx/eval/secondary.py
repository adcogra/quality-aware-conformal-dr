"""Secondary analyses of the plan (preregistration/analysis_plan_P1.md, sections 1 and 4): descriptive only."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import mannwhitneyu, norm


def jonckheere_terpstra(values, groups) -> dict[str, float]:
    """Jonckheere-Terpstra test of an increasing trend of `values` over ordered integer `groups`.

    J is the sum over the pairs of groups i < j of the Mann-Whitney count of (x_j > x_i), ties
    counted as one half. Normal approximation without tie correction, one-sided p for an
    increasing trend. Images are treated as independent: a robustness check, not a criterion.
    """
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    levels = sorted(set(groups.tolist()))
    samples = [values[groups == level] for level in levels]
    sizes = np.array([len(s) for s in samples], dtype=float)
    if len(levels) < 2 or (sizes == 0).any():
        return {"statistic": float("nan"), "z": float("nan"), "p_increasing": float("nan")}
    j = 0.0
    for a in range(len(samples)):
        for b in range(a + 1, len(samples)):
            j += float(mannwhitneyu(samples[b], samples[a], alternative="two-sided").statistic)
    n = sizes.sum()
    mean = (n * n - (sizes ** 2).sum()) / 4
    variance = (n * n * (2 * n + 3) - (sizes ** 2 * (2 * sizes + 3)).sum()) / 72
    z = (j - mean) / math.sqrt(variance)
    return {"statistic": j, "z": float(z), "p_increasing": float(norm.sf(z))}


def stratum_prevalence_score(strata_calibration, labels_calibration, strata_eval) -> np.ndarray:
    """Trivial classifier that only knows the quality stratum: the referable prevalence of the
    stratum in the calibration data (NaN for images without a stratum)."""
    strata_calibration = np.asarray(strata_calibration, dtype=object)
    labels = np.asarray(labels_calibration, dtype=float)
    prevalence = {s: float(labels[strata_calibration == s].mean()) for s in set(strata_calibration.tolist()) if s is not None}
    return np.array([prevalence.get(s, float("nan")) for s in np.asarray(strata_eval, dtype=object)], dtype=float)


def encode_sets(sets: np.ndarray) -> np.ndarray:
    """Prediction sets as text: "", "0", "1" or "01"."""
    return np.array([("0" if row[0] else "") + ("1" if row[1] else "") for row in np.asarray(sets, dtype=bool)], dtype=object)
