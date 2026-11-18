"""Split conformal prediction for referable DR: LAC and APS, marginal and Mondrian.

Labels are {0, 1}; a prediction set is a subset of {0, 1}. Thresholds come from calib_C and
are applied to the evaluation images. Mondrian computes one threshold per group (quality
stratum: EyeQ or the one predicted by regime (c)'s head), which targets coverage within each
group. APS is randomised with a seed. Coverage is reported per group and per class.
"""

from __future__ import annotations

import math

import numpy as np


def _class_probabilities(p_positive) -> np.ndarray:
    p = np.clip(np.asarray(p_positive, dtype=float), 0, 1)
    return np.stack([1 - p, p], axis=1)


def _quantile(scores: np.ndarray, alpha: float) -> float:
    """Conformal quantile: the ceil((n + 1)(1 - alpha))-th smallest score, inf if n is too small."""
    n = len(scores)
    rank = math.ceil((n + 1) * (1 - alpha))
    if n == 0 or rank > n:
        return float("inf")
    return float(np.sort(scores)[rank - 1])


def lac_scores(p_positive, labels) -> np.ndarray:
    probs = _class_probabilities(p_positive)
    return 1 - probs[np.arange(len(probs)), np.asarray(labels, dtype=int)]


def aps_scores(p_positive, labels, rng: np.random.Generator) -> np.ndarray:
    """Randomised APS score of the true class: mass of the classes ranked above it plus U * its own."""
    probs = _class_probabilities(p_positive)
    labels = np.asarray(labels, dtype=int)
    own = probs[np.arange(len(probs)), labels]
    above = np.where(probs[np.arange(len(probs)), 1 - labels] > own, probs[np.arange(len(probs)), 1 - labels], 0.0)
    return above + rng.random(len(probs)) * own


def calibrate(method: str, p_calib, y_calib, alpha: float, groups_calib=None, seed: int = 0) -> dict:
    """Thresholds: {"__all__": t} for marginal, or one per group for Mondrian."""
    rng = np.random.default_rng(seed)
    scores = lac_scores(p_calib, y_calib) if method == "lac" else aps_scores(p_calib, y_calib, rng)
    if groups_calib is None:
        return {"__all__": _quantile(scores, alpha)}
    groups_calib = np.asarray(groups_calib, dtype=object)
    return {g: _quantile(scores[groups_calib == g], alpha) for g in sorted(set(groups_calib), key=str)}


def predict_sets(method: str, p_eval, thresholds: dict, groups_eval=None, seed: int = 1) -> np.ndarray:
    """Prediction sets for the evaluation images; a group unseen in calibration gets the full set."""
    rng = np.random.default_rng(seed)
    p_eval = np.asarray(p_eval, dtype=float)
    if groups_eval is None:
        t = np.full(len(p_eval), thresholds["__all__"])
    else:
        t = np.array([thresholds.get(g, float("inf")) for g in np.asarray(groups_eval, dtype=object)])
    if method == "lac":
        return 1 - _class_probabilities(p_eval) <= t[:, None]
    probs = _class_probabilities(p_eval)
    u = rng.random(len(probs))
    sets = np.zeros_like(probs, dtype=bool)
    for y in (0, 1):
        own, other = probs[:, y], probs[:, 1 - y]
        sets[:, y] = np.where(other > own, other, 0.0) + u * own <= t
    return sets


def calibrate_class_conditional(method: str, p_calib, y_calib, alpha: float, groups_calib=None, seed: int = 0) -> dict:
    """Label-conditional thresholds, one per (group, class) cell ("__all__" as group if marginal).

    Exploratory (added after the dress rehearsal on validation, before test was opened): targets coverage within each class of
    each quality stratum. A cell too small for the conformal quantile gets an infinite threshold.
    """
    rng = np.random.default_rng(seed)
    scores = lac_scores(p_calib, y_calib) if method == "lac" else aps_scores(p_calib, y_calib, rng)
    labels = np.asarray(y_calib, dtype=int)
    groups = np.full(len(labels), "__all__", dtype=object) if groups_calib is None else np.asarray(groups_calib, dtype=object)
    return {(g, c): _quantile(scores[(groups == g) & (labels == c)], alpha)
            for g in sorted(set(groups), key=str) for c in (0, 1)}


def predict_sets_class_conditional(method: str, p_eval, thresholds: dict, groups_eval=None, seed: int = 1) -> np.ndarray:
    """Sets with the threshold of the (group, candidate class) cell; an unseen cell includes the class."""
    rng = np.random.default_rng(seed)
    probs = _class_probabilities(p_eval)
    groups = np.full(len(probs), "__all__", dtype=object) if groups_eval is None else np.asarray(groups_eval, dtype=object)
    u = rng.random(len(probs))
    sets = np.zeros_like(probs, dtype=bool)
    for y in (0, 1):
        t = np.array([thresholds.get((g, y), float("inf")) for g in groups])
        own, other = probs[:, y], probs[:, 1 - y]
        score = 1 - own if method == "lac" else np.where(other > own, other, 0.0) + u * own
        sets[:, y] = score <= t
    return sets


def missed_referable_rate(sets: np.ndarray, labels, mask=None) -> float:
    """Share of referable images (label 1) whose set is exactly {not referable}: silent misses."""
    labels = np.asarray(labels, dtype=int)
    positives = labels == 1 if mask is None else (labels == 1) & np.asarray(mask, dtype=bool)
    if not positives.any():
        return float("nan")
    return float((sets[positives, 0] & ~sets[positives, 1]).mean())


def coverage_report(sets: np.ndarray, labels, groups=None) -> dict[str, dict[str, float]]:
    """Coverage and mean set size overall, per group and per class."""
    labels = np.asarray(labels, dtype=int)
    covered = sets[np.arange(len(labels)), labels]
    size = sets.sum(axis=1)
    masks = {"all": np.ones(len(labels), dtype=bool), "class_0": labels == 0, "class_1": labels == 1}
    if groups is not None:
        groups = np.asarray(groups, dtype=object)
        for g in sorted(set(groups), key=str):
            masks[f"group_{g}"] = groups == g
            for c in (0, 1):
                masks[f"group_{g}_class_{c}"] = (groups == g) & (labels == c)
    return {name: {"n": int(m.sum()), "coverage": float(covered[m].mean()) if m.any() else float("nan"),
                   "mean_size": float(size[m].mean()) if m.any() else float("nan"),
                   "empty": float((size[m] == 0).mean()) if m.any() else float("nan"),
                   "full": float((size[m] == 2).mean()) if m.any() else float("nan")} for name, m in masks.items()}
