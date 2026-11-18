"""Block B (JBHI submission): metric functions of the extra analyses.

Exploratory analyses added after the test set was opened. Nothing here changes H1-H4, their
criteria or any frozen result: these functions only re-read saved per-image predictions. They use
the frozen conformal functions (`retdx.eval.conformal`) for calibration and sets. numpy only.

Set encoding: a boolean array (n, 2); column k says whether class k is in the set.
Clinical policy of a set: {1} = automatic referral, {0} = automatic rescreen, {0,1} and the
empty set = deferred to a human grader.
"""

from __future__ import annotations

import math

import numpy as np

from retdx.eval.conformal import calibrate_class_conditional

ANALYSIS_STATUS = "exploratory_post_test"
CATEGORIES = ("set_0", "set_1", "set_01", "set_empty")


def categories(sets: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean masks of the four set types."""
    s0, s1 = sets[:, 0].astype(bool), sets[:, 1].astype(bool)
    return {"set_0": s0 & ~s1, "set_1": s1 & ~s0, "set_01": s0 & s1, "set_empty": ~s0 & ~s1}


SET_VOCABULARY = {"": (False, False), "0": (True, False), "1": (False, True), "01": (True, True)}  # encode_sets


def parse_sets(cells) -> np.ndarray:
    """Saved set columns, read as text, -> boolean (n, 2).

    The pipeline writes sets with retdx.eval.secondary.encode_sets: "" = empty set, "0", "1" and
    "01" = {0, 1}. Columns must be read with dtype=str and keep_default_na=False: read as numbers,
    "01" becomes 1 and "" becomes NaN. Any other value is an error.
    """
    out = np.zeros((len(cells), 2), dtype=bool)
    for i, cell in enumerate(cells):
        if not isinstance(cell, str) or cell not in SET_VOCABULARY:
            raise ValueError(f"set cell outside the vocabulary {sorted(SET_VOCABULARY)}: {cell!r}")
        out[i] = SET_VOCABULARY[cell]
    return out


def operational_indicators(sets: np.ndarray, y) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-image numerator and denominator indicators of every operational metric.

    Each metric is sum(w * num) / sum(w * den) for image weights w (1 for the point estimate, the
    bootstrap multiplicities for a resample), so point estimate and bootstrap share one definition.
    """
    y = np.asarray(y, dtype=int)
    c = categories(sets)
    ones = np.ones(len(y), dtype=bool)
    pos, neg = y == 1, y == 0
    deferred = c["set_01"] | c["set_empty"]
    out = {f"frac_{k}": (v, ones) for k, v in c.items()}
    out.update({
        "automatic": (c["set_0"] | c["set_1"], ones),
        "deferred": (deferred, ones),
        "missed_referable": (c["set_0"] & pos, pos),
        "sensitivity_system": (~c["set_0"] & pos, pos),       # 1 - missed: the grader resolves deferrals correctly
        "sensitivity_automatic": (c["set_1"] & pos, pos),
        "specificity_system": (~c["set_1"] & neg, neg),       # 1 - share of non-referables automatically referred
        "coverage": (sets[np.arange(len(y)), y], ones),
        "coverage_referable": (sets[:, 1] & pos, pos),
        "coverage_non_referable": (sets[:, 0] & neg, neg),
        "mean_size": (sets.sum(axis=1).astype(float), ones),
    })
    return out


def patient_decisions(sets: np.ndarray, y, patient) -> dict[str, np.ndarray]:
    """Patient-level policy: refer if any eye is {1}; else defer if any eye is deferred; else rescreen.

    A patient is referable if any eye is. Returns arrays over patients (sorted by id) and, per
    image, the index of its patient.
    """
    y = np.asarray(y, dtype=int)
    patient = np.asarray(patient, dtype=object)
    ids, inverse = np.unique(patient.astype(str), return_inverse=True)
    c = categories(sets)
    n = len(ids)
    refer = np.bincount(inverse, weights=c["set_1"], minlength=n) > 0
    defer_any = np.bincount(inverse, weights=c["set_01"] | c["set_empty"], minlength=n) > 0
    referable = np.bincount(inverse, weights=y, minlength=n) > 0
    defer = ~refer & defer_any
    rescreen = ~refer & ~defer_any
    return {"patient": ids, "image_patient": inverse, "referable": referable, "refer": refer, "defer": defer, "rescreen": rescreen}


def patient_indicators(dec: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Numerator and denominator indicators over patients (same convention as images)."""
    ones = np.ones(len(dec["patient"]), dtype=bool)
    pos, neg = dec["referable"], ~dec["referable"]
    return {
        "frac_refer": (dec["refer"], ones), "frac_defer": (dec["defer"], ones), "frac_rescreen": (dec["rescreen"], ones),
        "missed_referable": (dec["rescreen"] & pos, pos),
        "sensitivity_system": (~dec["rescreen"] & pos, pos),
        "sensitivity_automatic": (dec["refer"] & pos, pos),
        "specificity_system": (~dec["refer"] & neg, neg),
    }


def weighted_rates(indicators: dict, mask: np.ndarray, weights: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Rates of the indicators restricted to `mask`. `weights` is (B, n) or None (point estimate).

    Returns a float (point) or an array of B values per metric; NaN when the denominator is 0.
    """
    mask = np.asarray(mask, dtype=bool)
    out = {}
    for name, (num, den) in indicators.items():
        num = np.where(mask, np.asarray(num, dtype=float), 0.0)
        den = np.where(mask, np.asarray(den, dtype=float), 0.0)
        if weights is None:
            d = den.sum()
            out[name] = float(num.sum() / d) if d > 0 else float("nan")
        else:
            d = weights @ den
            with np.errstate(invalid="ignore", divide="ignore"):
                out[name] = np.where(d > 0, (weights @ num) / np.where(d > 0, d, 1), np.nan)
    return out


def cluster_weights(clusters, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n_images) multiplicities of a cluster bootstrap: clusters drawn with replacement,
    every image of a drawn cluster enters as many times as its cluster is drawn."""
    clusters = np.asarray(clusters, dtype=object).astype(str)
    ids, inverse = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)) for _ in range(n_boot)])
    return counts[:, inverse].astype(np.float32)


def percentile_interval(values, level: float = 0.95) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if np.all(np.isnan(values)):
        return float("nan"), float("nan")
    tail = (1 - level) / 2
    return float(np.nanquantile(values, tail)), float(np.nanquantile(values, 1 - tail))


def asymmetric_class_thresholds(p_calib, y_calib, groups_calib, alpha_referable: float, alpha_non_referable: float) -> dict:
    """Stratum x class LAC thresholds with alpha_1 for the referable cells and alpha_0 for the others.

    Uses the frozen class-conditional calibration twice and keeps, from each call, the cells of its
    class. A cell too small for its alpha gets an infinite threshold (the class is always included).
    """
    t1 = calibrate_class_conditional("lac", p_calib, y_calib, alpha_referable, groups_calib)
    t0 = calibrate_class_conditional("lac", p_calib, y_calib, alpha_non_referable, groups_calib)
    return {key: (t1 if key[1] == 1 else t0)[key] for key in t1}


def min_cell_size(alpha: float) -> int:
    """Smallest calibration cell with a finite conformal threshold: ceil((n + 1)(1 - alpha)) <= n."""
    n = 1
    while math.ceil((n + 1) * (1 - alpha)) > n:
        n += 1
    return n


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """Two-sided exact McNemar test: binomial(n = discordant pairs, p = 1/2) on the smaller count.

    p = min(1, 2 * P(X <= min(b, c))); 1.0 when there are no discordant pairs.
    """
    b, c = int(only_first), int(only_second)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def resample_to_prevalence(labels, prevalence: float, rng: np.random.Generator) -> np.ndarray:
    """Indices that keep the group size and fix its share of referables, drawing with replacement
    within each class. Returns an empty array if the group lacks a class that is needed."""
    labels = np.asarray(labels, dtype=int)
    n = len(labels)
    n_pos = int(round(prevalence * n))
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    if (n_pos > 0 and len(pos) == 0) or (n - n_pos > 0 and len(neg) == 0):
        return np.array([], dtype=int)
    return np.concatenate([rng.choice(pos, n_pos, replace=True), rng.choice(neg, n - n_pos, replace=True)])


def connected_clusters(images, edges) -> np.ndarray:
    """Cluster of every image: the connected component of the graph whose edges are the given pairs
    (for Messidor-2, same patient and v3 duplicate). Named after its smallest image; an image with
    no edge is its own cluster. Edges with an image outside `images` are ignored."""
    images = [str(i) for i in images]
    parent = {i: i for i in images}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in edges:
        a, b = str(a), str(b)
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in images], dtype=object)


def units_split(units, n_cal: int, rng: np.random.Generator) -> np.ndarray:
    """Boolean calibration mask: units (patients or duplicate components) in random order, each
    added while the cumulative number of images does not exceed n_cal (stop at the first that would)."""
    units = np.asarray(units, dtype=object).astype(str)
    ids, inverse, sizes = np.unique(units, return_inverse=True, return_counts=True)
    order = rng.permutation(len(ids))
    total, chosen = 0, np.zeros(len(ids), dtype=bool)
    for u in order:
        if total + sizes[u] > n_cal:
            break
        chosen[u] = True
        total += sizes[u]
    return chosen[inverse]
