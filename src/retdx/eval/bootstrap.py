"""Cluster bootstrap and Holm correction.

Images of one patient (or of one duplicate component in Messidor-2) are not independent, so
clusters are resampled with replacement. For conformal coverage the calibration clusters are
resampled too, because the threshold varies with calib_C (Silva-Rodríguez and Konukoglu).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def _cluster_index(clusters) -> list[np.ndarray]:
    clusters = np.asarray(clusters, dtype=object)
    _, inverse = np.unique(clusters.astype(str), return_inverse=True)
    # Same groups, in the same order, as [flatnonzero(inverse == k) for k], in one pass.
    order = np.argsort(inverse, kind="stable")
    return np.split(order, np.cumsum(np.bincount(inverse))[:-1])


def _draw(groups: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    picked = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[k] for k in picked])


def resample(clusters, rng: np.random.Generator) -> np.ndarray:
    """Image indices of one bootstrap sample of the clusters."""
    return _draw(_cluster_index(clusters), rng)


def make_resamples(clusters, n_boot: int = 2000, seed: int = 0, calibration_clusters=None) -> list:
    """The resamples that `bootstrap_samples` draws for these clusters and seed, computed once.

    A list of index arrays or, with calibration clusters, of (index, calibration index) pairs.
    Passing it back as `resamples` gives exactly the same values without regrouping the
    clusters for every statistic.
    """
    rng = np.random.default_rng(seed)
    groups = _cluster_index(clusters)
    calibration = None if calibration_clusters is None else _cluster_index(calibration_clusters)
    out = []
    for _ in range(n_boot):
        index = _draw(groups, rng)
        out.append(index if calibration is None else (index, _draw(calibration, rng)))
    return out


def bootstrap_samples(statistic: Callable[..., float], clusters, n_boot: int = 2000, seed: int = 0,
                      calibration_clusters=None, resamples: list | None = None) -> np.ndarray:
    """Bootstrap distribution of `statistic(index)` or, with calibration clusters, of
    `statistic(index, calibration_index)` with both sets resampled independently. The same
    seed and clusters give the same resamples, so two statistics computed with the same seed
    are paired. `resamples` (from `make_resamples`) reuses precomputed resamples."""
    if resamples is None:
        resamples = make_resamples(clusters, n_boot, seed, calibration_clusters)
    if calibration_clusters is None:
        return np.asarray([statistic(index) for index in resamples], dtype=float)
    return np.asarray([statistic(index, calibration_index) for index, calibration_index in resamples], dtype=float)


def interval(values, level: float = 0.95) -> tuple[float, float]:
    tail = (1 - level) / 2
    return float(np.nanquantile(values, tail)), float(np.nanquantile(values, 1 - tail))


def bootstrap(statistic: Callable[..., float], clusters, n_boot: int = 2000, seed: int = 0, level: float = 0.95,
              calibration_clusters=None) -> dict[str, float]:
    """Percentile interval of the bootstrap distribution (see `bootstrap_samples`)."""
    values = bootstrap_samples(statistic, clusters, n_boot, seed, calibration_clusters)
    low, high = interval(values, level)
    return {"low": low, "high": high, "mean": float(np.nanmean(values)), "n_boot": n_boot}


def _bootstrap_p(values: np.ndarray, kind: str, bound: float) -> float:
    """Smallest two-sided level alpha at which the percentile interval meets the criterion."""
    values = values[~np.isnan(values)]
    failing = np.mean(values <= bound) if kind == "lower_gt" else np.mean(values < bound) if kind == "lower_ge" \
        else np.mean(values >= bound)
    return float(min(1.0, 2 * failing))


def holm_intervals(samples: dict[str, np.ndarray], criteria: dict[str, tuple[str, float]],
                   family_level: float = 0.95) -> list[dict]:
    """Holm on confidence levels for interval criteria (preregistration/analysis_plan_P1.md, section 3).

    `criteria[name]` is (kind, bound) with kind "lower_gt" (lower limit > bound), "lower_ge"
    (lower limit >= bound) or "upper_lt" (upper limit < bound). Contrasts are ordered by their
    bootstrap p (the smallest alpha at which the criterion holds); the j-th of m is evaluated
    with the interval of level 1 - (1 - family_level) / (m - j + 1), and once one fails, it and
    all the following are not accepted.
    """
    alpha = 1 - family_level
    names = sorted(criteria, key=lambda name: _bootstrap_p(samples[name], *criteria[name]))
    m, failed, out = len(names), False, []
    for j, name in enumerate(names):
        kind, bound = criteria[name]
        level = 1 - alpha / (m - j)
        low, high = interval(samples[name], level)
        met = low > bound if kind == "lower_gt" else low >= bound if kind == "lower_ge" else high < bound
        accepted = met and not failed
        failed = failed or not met
        raw_low, raw_high = interval(samples[name], family_level)
        out.append({"contrast": name, "criterion": f"{kind} {bound}", "p_bootstrap": _bootstrap_p(samples[name], kind, bound),
                    "rank": j + 1, "adjusted_level": level, "low_adjusted": low, "high_adjusted": high,
                    "low_95": raw_low, "high_95": raw_high, "met_adjusted": bool(met), "accepted": bool(accepted)})
    return out


def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values, in the original order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * p[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def fixed_sequence(steps: list[tuple[str, np.ndarray, str, float]], level: float = 0.95) -> list[dict]:
    """Fixed-sequence (gatekeeping) testing of interval criteria (preregistration/analysis_plan_P1.md, section 3).

    `steps` are (name, bootstrap samples, kind, bound) in the pre-registered order; kind as in
    `holm_intervals`. Each step uses the unadjusted `level` interval and is confirmatory only
    if every previous step was accepted; after the first failure the rest are reported as
    exploratory. The family-wise error stays at 1 - level without splitting alpha.
    """
    out, gate_open = [], True
    for order, (name, values, kind, bound) in enumerate(steps, start=1):
        low, high = interval(values, level)
        met = low > bound if kind == "lower_gt" else low >= bound if kind == "lower_ge" else high < bound
        out.append({"contrast": name, "order": order, "criterion": f"{kind} {bound}", "low_95": low, "high_95": high,
                    "met": bool(met), "confirmatory": gate_open, "accepted": bool(met and gate_open)})
        gate_open = gate_open and met
    return out
