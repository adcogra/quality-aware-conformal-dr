#!/usr/bin/env python
"""Independent verification of the P1 phase-4 evaluation.

This script recomputes, from the per-image prediction files and the manifest,
the main phase-4 quantities with code written independently of the original
evaluation pipeline. It depends only on the Python standard library and numpy.

For each regime (a, b, c) it:

1. fits one temperature T on ``calib_T`` (binary NLL of the ensemble mean of
   ``sigmoid(logit_m / T)``, golden-section search on log T);
2. recomputes total / aleatoric / epistemic uncertainty from its own member
   probabilities;
3. computes the AUC (Mann-Whitney, average ranks) on test by EyeQ stratum;
4. calibrates binary LAC conformal sets (alpha = 0.10) on ``calib_C``
   (marginal, Mondrian by EyeQ, Mondrian by predicted stratum and Mondrian by
   EyeQ x class) and evaluates them on test;
5. computes the Spearman correlations of H2 on test and on the synthetic
   degradation of Good test images.

It then computes the H1 paired AUC differences and paired cluster bootstrap
percentile intervals (one shared set of cluster resamples for all statistics,
calibration kept fixed), and a Holm step-down on confidence levels for the
three confirmatory H2 contrasts of regime c.

With ``--messidor-grades`` it also evaluates the external Messidor-2 test:
label checks against the adjudicated grades, AUC with the calib_T temperature,
LAC coverage with the calib_C thresholds (marginal and Mondrian by predicted
stratum) and a separate cluster bootstrap on the Messidor-2 clusters.

Values of the original pipeline (``p_temperature``, ``p_raw``, ``total``,
``aleatoric``, ``epistemic``) are only used for side-by-side checks.

Usage::

    python scripts/verify_phase4.py --predictions DIR --manifest FILE \
        --output FILE.json [--n-boot 2000] [--seed 777]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

REGIMES = ("a", "b", "c")
EYEQ_STRATA = ("Good", "Usable", "Reject")
ORDINAL = {"Good": 0, "Usable": 1, "Reject": 2}
CORE_TABLES = ("calib_T", "calib_C", "test")
SYNTH_LEVELS = ("none", "mild", "moderate", "severe")
SYNTH_TABLES = tuple(f"test_good_at_{lvl}" for lvl in SYNTH_LEVELS)
AUC_STRATA = ("all", "with_eyeq", "Good", "Usable", "Reject", "low")
REPORT_STRATA = ("all", "with_eyeq", "Good", "Usable", "Reject", "low")
CONFORMAL_METHODS = ("marginal", "mondrian_eyeq", "mondrian_pred", "mondrian_eyeq_x_class")
BOOT_COVERAGE_METHODS = ("marginal", "mondrian_eyeq", "mondrian_pred")
EPS = 1e-12
LOG_T_BOUNDS = (math.log(0.05), math.log(20.0))
LOGIT_RE = re.compile(r"^logit_member(\d+)$")
REQUIRED_COLUMNS = ("image", "label", "eyeq", "predicted_stratum", "cluster")
OPTIONAL_FLOAT_COLUMNS = ("p_temperature", "p_raw", "total", "aleatoric", "epistemic")
MANIFEST_COLUMNS = ("image", "referable", "quality", "partition")
MAX_EXAMPLES = 5


def log(msg: str) -> None:
    """Print a progress message to stderr."""
    print(f"[verify_phase4 {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def norm_str(value: str | None) -> str:
    """Strip a CSV cell and map the usual missing-value spellings to ''."""
    s = (value or "").strip()
    if s.lower() in {"", "nan", "none", "null", "na", "n/a"}:
        return ""
    return s


def parse_binary(value: str | None) -> int:
    """Parse a 0/1 label written as 0/1, 0.0/1.0 or True/False."""
    s = (value or "").strip().lower()
    if s in {"1", "true", "t", "yes"}:
        return 1
    if s in {"0", "false", "f", "no"}:
        return 0
    f = float(s)
    if f == 1.0:
        return 1
    if f == 0.0:
        return 0
    raise ValueError(f"not a binary label: {value!r}")


def parse_float(value: str | None) -> float:
    s = norm_str(value)
    return float(s) if s else float("nan")


class Table:
    """A per-image prediction table read from one ``{regime}__{table}.csv``."""

    def __init__(self, image, label, eyeq, pred, cluster, logits, extra, path=""):
        self.image = list(image)
        self.label = np.asarray(label, dtype=np.int64)
        self.eyeq = np.asarray(eyeq, dtype=object)
        self.pred = np.asarray(pred, dtype=object)
        self.cluster = list(cluster)
        self.logits = np.asarray(logits, dtype=np.float64)
        self.extra = dict(extra)  # column -> float array (may be absent)
        self.path = str(path)

    def __len__(self) -> int:
        return len(self.image)

    @classmethod
    def read(cls, path: Path) -> "Table":
        with open(path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            header = [h.strip() for h in (reader.fieldnames or [])]
            reader.fieldnames = header
            missing = [c for c in REQUIRED_COLUMNS if c not in header]
            if missing:
                raise ValueError(f"{path}: missing columns {missing}")
            logit_cols = sorted(
                (int(m.group(1)), h) for h in header if (m := LOGIT_RE.match(h))
            )
            if not logit_cols:
                raise ValueError(f"{path}: no logit_member* columns")
            logit_names = [h for _, h in logit_cols]
            extra_cols = [c for c in OPTIONAL_FLOAT_COLUMNS if c in header]
            image, label, eyeq, pred, cluster, logits = [], [], [], [], [], []
            extra = {c: [] for c in extra_cols}
            for row in reader:
                image.append(row["image"].strip())
                label.append(parse_binary(row["label"]))
                eyeq.append(norm_str(row["eyeq"]))
                pred.append(norm_str(row["predicted_stratum"]))
                cluster.append(row["cluster"].strip())
                logits.append([float(row[c]) for c in logit_names])
                for c in extra_cols:
                    extra[c].append(parse_float(row[c]))
        if len(set(image)) != len(image):
            raise ValueError(f"{path}: duplicated image names")
        logits_arr = np.asarray(logits, dtype=np.float64).reshape(len(image), len(logit_names))
        if not np.all(np.isfinite(logits_arr)):
            raise ValueError(f"{path}: non-finite logits")
        return cls(
            image, label, eyeq, pred, cluster, logits_arr,
            {c: np.asarray(v, dtype=np.float64) for c, v in extra.items()}, path,
        )

    def take(self, idx) -> "Table":
        idx = np.asarray(idx, dtype=np.int64)
        return Table(
            [self.image[i] for i in idx], self.label[idx], self.eyeq[idx], self.pred[idx],
            [self.cluster[i] for i in idx], self.logits[idx],
            {c: v[idx] for c, v in self.extra.items()}, self.path,
        )


def read_manifest(path: Path) -> dict[str, dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = [h.strip() for h in (reader.fieldnames or [])]
        reader.fieldnames = header
        missing = [c for c in MANIFEST_COLUMNS if c not in header]
        if missing:
            raise ValueError(f"{path}: missing manifest columns {missing}")
        out: dict[str, dict[str, str]] = {}
        dup = 0
        for row in reader:
            name = row["image"].strip()
            if name in out:
                dup += 1
            out[name] = row
    if dup:
        raise ValueError(f"{path}: {dup} duplicated image names in the manifest")
    return out


# ---------------------------------------------------------------------------
# Core numerics
# ---------------------------------------------------------------------------


def sigmoid(x):
    """Numerically stable logistic function."""
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=np.float64)))


def member_probs(logits, T: float):
    return sigmoid(np.asarray(logits, dtype=np.float64) / T)


def ensemble_prob(logits, T: float = 1.0):
    """p = mean_m sigmoid(logit_m / T)."""
    return member_probs(logits, T).mean(axis=1)


def binary_nll(p, y) -> float:
    pc = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    y = np.asarray(y, dtype=np.float64)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def golden_section(f, a: float, b: float, tol: float = 1e-8, max_iter: int = 500) -> float:
    """Minimise a unimodal 1-D function on [a, b] by golden-section search."""
    invphi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - invphi * (b - a)
    d = a + invphi * (b - a)
    fc, fd = f(c), f(d)
    it = 0
    while (b - a) > tol and it < max_iter:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - invphi * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + invphi * (b - a)
            fd = f(d)
        it += 1
    return 0.5 * (a + b)


def fit_temperature(logits, y, bounds=LOG_T_BOUNDS, n_grid: int = 401, tol: float = 1e-8) -> dict:
    """Fit one temperature common to all members by minimising the binary NLL.

    A dense grid on log T locates the basin; golden-section search refines it
    within the two neighbouring grid cells. The best of the refined point and
    the grid minimum is returned.
    """
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y)

    def nll_logt(lt: float) -> float:
        return binary_nll(ensemble_prob(logits, math.exp(lt)), y)

    grid = np.linspace(bounds[0], bounds[1], n_grid)
    vals = np.array([nll_logt(g) for g in grid])
    i = int(np.argmin(vals))
    lo = grid[max(i - 1, 0)]
    hi = grid[min(i + 1, n_grid - 1)]
    lt = golden_section(nll_logt, lo, hi, tol=tol)
    f_lt = nll_logt(lt)
    if vals[i] < f_lt:
        lt, f_lt = float(grid[i]), float(vals[i])
    at_boundary = bool(abs(lt - bounds[0]) < 1e-6 or abs(lt - bounds[1]) < 1e-6)
    return {
        "T": float(math.exp(lt)),
        "log_T": float(lt),
        "nll": float(f_lt),
        "nll_at_T1": float(binary_nll(ensemble_prob(logits, 1.0), y)),
        "at_boundary": at_boundary,
        "n": int(len(y)),
    }


def binary_entropy(p):
    """Binary entropy in nats with clipping at 1e-12."""
    pc = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    return -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc))


def uncertainty(logits, T: float) -> dict:
    """Total, aleatoric and epistemic uncertainty from the member probabilities."""
    q = member_probs(logits, T)
    total = binary_entropy(q.mean(axis=1))
    aleatoric = binary_entropy(q).mean(axis=1)
    epistemic = np.maximum(total - aleatoric, 0.0)
    return {"total": total, "aleatoric": aleatoric, "epistemic": epistemic}


def rank_average(x):
    """1-based ranks with ties replaced by their average rank."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n == 0:
        return np.zeros(0)
    if not np.all(np.isfinite(x)):
        raise ValueError("rank_average: non-finite values")
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    bounds = np.flatnonzero(xs[1:] != xs[:-1]) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [n]))
    avg = (starts + 1 + ends) / 2.0
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat(avg, ends - starts)
    return ranks


def auc(scores, labels) -> float:
    """Mann-Whitney AUC: P(score_pos > score_neg) + 0.5 P(tie)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    pos = labels == 1
    n1 = int(pos.sum())
    n0 = int(labels.shape[0] - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rank_average(scores)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def pearson(x, y) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape[0] < 2:
        return float("nan")
    xc = x - x.mean()
    yc = y - y.mean()
    den = math.sqrt(float(np.dot(xc, xc)) * float(np.dot(yc, yc)))
    if den == 0.0:
        return float("nan")
    return float(np.dot(xc, yc) / den)


def spearman(x, y) -> float:
    """Spearman correlation: Pearson correlation of average ranks."""
    return pearson(rank_average(x), rank_average(y))


def quantile(values, q: float) -> float:
    """Linear-interpolation quantile (Hyndman-Fan type 7) of the finite values."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    v = v[np.isfinite(v)]
    n = v.shape[0]
    if n == 0:
        return float("nan")
    h = (n - 1) * q
    lo = int(math.floor(h))
    hi = min(lo + 1, n - 1)
    return float(v[lo] + (h - lo) * (v[hi] - v[lo]))


# ---------------------------------------------------------------------------
# Conformal (binary LAC)
# ---------------------------------------------------------------------------


def lac_rank(n: int, alpha: float) -> int:
    """k = ceil((n + 1)(1 - alpha)), computed in exact rational arithmetic."""
    a = Fraction(str(alpha))
    return int(math.ceil((n + 1) * (1 - a)))


def lac_threshold(scores, alpha: float) -> float:
    """k-th smallest calibration score, or +inf if k > n."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = s.shape[0]
    k = lac_rank(n, alpha)
    if k > n:
        return float("inf")
    return float(s[k - 1])


def class_score(p, c: int):
    """Nonconformity of class c: 1 - p_c with p_1 = p and p_0 = 1 - p."""
    p = np.asarray(p, dtype=np.float64)
    p_c = p if c == 1 else 1.0 - p
    return 1.0 - p_c


def true_class_score(p, y):
    y = np.asarray(y)
    return np.where(y == 1, class_score(p, 1), class_score(p, 0))


def calibrate_conformal(method: str, p_cal, y_cal, eyeq_cal, pred_cal, alpha: float) -> dict:
    """Thresholds (and calibration sizes) of one LAC variant on calib_C."""
    s = true_class_score(p_cal, y_cal)
    y_cal = np.asarray(y_cal)
    eyeq_cal = np.asarray(eyeq_cal, dtype=object)
    pred_cal = np.asarray(pred_cal, dtype=object)
    thr: dict[str, float] = {}
    n: dict[str, int] = {}
    if method == "marginal":
        thr["all"] = lac_threshold(s, alpha)
        n["all"] = int(s.shape[0])
    elif method == "mondrian_eyeq":
        for g in EYEQ_STRATA:
            m = eyeq_cal == g
            thr[g] = lac_threshold(s[m], alpha)
            n[g] = int(m.sum())
    elif method == "mondrian_pred":
        groups = sorted(set(EYEQ_STRATA) | {str(v) for v in pred_cal if v != ""})
        for g in groups:
            m = pred_cal == g
            thr[g] = lac_threshold(s[m], alpha)
            n[g] = int(m.sum())
    elif method == "mondrian_eyeq_x_class":
        for g in EYEQ_STRATA:
            for c in (0, 1):
                m = (eyeq_cal == g) & (y_cal == c)
                key = f"{g}|{c}"
                thr[key] = lac_threshold(s[m], alpha)
                n[key] = int(m.sum())
    else:
        raise ValueError(f"unknown method {method}")
    return {"method": method, "thresholds": thr, "n_calib": n}


def predict_sets(cal: dict, p, eyeq, pred):
    """Return boolean arrays (in0, in1): membership of classes 0 and 1."""
    p = np.asarray(p, dtype=np.float64)
    eyeq = np.asarray(eyeq, dtype=object)
    pred = np.asarray(pred, dtype=object)
    n = p.shape[0]
    thr = cal["thresholds"]
    method = cal["method"]
    t0 = np.full(n, np.inf)
    t1 = np.full(n, np.inf)
    if method == "marginal":
        t0[:] = thr["all"]
        t1[:] = thr["all"]
    elif method == "mondrian_eyeq":
        for g in EYEQ_STRATA:
            m = eyeq == g
            t0[m] = thr[g]
            t1[m] = thr[g]
    elif method == "mondrian_pred":
        for g, t in thr.items():
            m = pred == g
            t0[m] = t
            t1[m] = t
    elif method == "mondrian_eyeq_x_class":
        for g in EYEQ_STRATA:
            m = eyeq == g
            t0[m] = thr[f"{g}|0"]
            t1[m] = thr[f"{g}|1"]
    in0 = class_score(p, 0) <= t0
    in1 = class_score(p, 1) <= t1
    return in0, in1


def conformal_summary(in0, in1, y, masks: dict) -> dict:
    y = np.asarray(y)
    covered = np.where(y == 1, in1, in0)
    size = in0.astype(np.int64) + in1.astype(np.int64)
    missed = in0 & ~in1
    out = {"coverage": {}, "n_test": {}, "missed_referable_rate": {}, "n_test_referable": {}}
    for name in REPORT_STRATA:
        m = masks[name]
        out["coverage"][name] = float(covered[m].mean()) if m.any() else float("nan")
        out["n_test"][name] = int(m.sum())
        mp = m & (y == 1)
        out["missed_referable_rate"][name] = float(missed[mp].mean()) if mp.any() else float("nan")
        out["n_test_referable"][name] = int(mp.sum())
    r = masks["Reject"]
    out["coverage_by_class_reject"] = {}
    out["n_test_by_class_reject"] = {}
    for c in (0, 1):
        mc = r & (y == c)
        out["coverage_by_class_reject"][str(c)] = float(covered[mc].mean()) if mc.any() else float("nan")
        out["n_test_by_class_reject"][str(c)] = int(mc.sum())
    out["mean_set_size_reject"] = float(size[r].mean()) if r.any() else float("nan")
    out["set_size_counts_reject"] = {str(k): int(((size == k) & r).sum()) for k in (0, 1, 2)}
    return out


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def encode_clusters(clusters) -> tuple[np.ndarray, list[str]]:
    """Map cluster labels to integer codes 0..K-1 (first-appearance order)."""
    codes: dict[str, int] = {}
    out = np.empty(len(clusters), dtype=np.int64)
    for i, c in enumerate(clusters):
        if c not in codes:
            codes[c] = len(codes)
        out[i] = codes[c]
    names = [None] * len(codes)
    for c, k in codes.items():
        names[k] = c
    return out, names


def resample_weights(rng: np.random.Generator, cluster_codes, n_clusters: int):
    """One cluster bootstrap resample, as an integer multiplicity per image.

    ``n_clusters`` clusters are drawn with replacement; every image of a drawn
    cluster gets weight equal to the number of times its cluster was drawn.
    Returns (image_weights, cluster_counts).
    """
    picks = rng.integers(0, n_clusters, size=n_clusters)
    counts = np.bincount(picks, minlength=n_clusters)
    return counts[np.asarray(cluster_codes)], counts


def expand(idx, w):
    """Image indices repeated according to their weights."""
    idx = np.asarray(idx, dtype=np.int64)
    return np.repeat(idx, np.asarray(w)[idx])


def run_bootstrap(stat_fn, cluster_codes, n_clusters: int, n_boot: int, seed: int, label: str):
    """Cluster bootstrap of a dict-valued statistic function of image weights.

    Returns (point estimates with unit weights, statistic names, draws array of
    shape (n_boot, n_stats)). One rng seeded with ``seed`` drives all resamples.
    """
    point = stat_fn(np.ones(len(cluster_codes), dtype=np.int64))
    names = list(point)
    draws = np.full((n_boot, len(names)), np.nan)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for b in range(n_boot):
        w, _ = resample_weights(rng, cluster_codes, n_clusters)
        st = stat_fn(w)
        draws[b] = [st[k] for k in names]
        if (b + 1) % 100 == 0 or b + 1 == n_boot:
            el = time.time() - t0
            log(f"{label} bootstrap {b + 1}/{n_boot} ({el:.0f} s elapsed, "
                f"~{el / (b + 1) * (n_boot - b - 1):.0f} s left)")
    return point, names, draws


def percentile_intervals(point: dict, names, draws, level: float = 0.95) -> dict:
    q = (1.0 - level) / 2.0
    out = {}
    for j, k in enumerate(names):
        col = draws[:, j]
        out[k] = {
            "estimate": point[k], "lo": quantile(col, q), "hi": quantile(col, 1.0 - q),
            "n_valid": int(np.isfinite(col).sum()),
        }
    return out


def bootstrap_p(values, bound: float = 0.0) -> float:
    """Bootstrap p of a lower-limit contrast "> bound": min(1, 2 * share(values <= bound))."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.shape[0] == 0:
        return float("nan")
    return float(min(1.0, 2.0 * float(np.mean(v <= bound))))


def holm_lower_limit(draws_by_name: dict, names, alpha: float = 0.05, bound: float = 0.0) -> dict:
    """Holm step-down on confidence levels for a family of lower-limit criteria.

    Contrasts are ordered by ascending bootstrap p (stable: ties keep the order
    of ``names``; NaN p goes last). The j-th of m contrasts uses the two-sided
    percentile interval of level 1 - alpha / (m - j + 1); its criterion is met
    if the lower limit is > bound. A contrast is accepted only if it and all
    earlier contrasts met their criterion.
    """
    names = list(names)
    m = len(names)
    pvals = {k: bootstrap_p(draws_by_name[k], bound) for k in names}
    order = sorted(
        range(m), key=lambda i: (math.isnan(pvals[names[i]]), 0.0 if math.isnan(pvals[names[i]]) else pvals[names[i]], i)
    )
    contrasts = {}
    still_accepting = True
    for j, i in enumerate(order, start=1):
        k = names[i]
        a_j = alpha / (m - j + 1)
        lo = quantile(draws_by_name[k], a_j / 2.0)
        hi = quantile(draws_by_name[k], 1.0 - a_j / 2.0)
        met = bool(np.isfinite(lo) and lo > bound)
        accepted = bool(still_accepting and met)
        if not accepted:
            still_accepting = False
        v = np.asarray(draws_by_name[k], dtype=np.float64)
        contrasts[k] = {
            "rank": j, "bootstrap_p": pvals[k], "adjusted_level": 1.0 - a_j,
            "lower_quantile": a_j / 2.0, "lo": lo, "hi": hi, "bound": bound,
            "criterion": f"lower limit > {bound:g}", "met": met, "accepted": accepted,
            "n_valid": int(np.isfinite(v).sum()),
        }
    return {
        "alpha": alpha, "m": m, "family_order_given": names,
        "order_by_p": [names[i] for i in order],
        "tie_rule": "stable sort by bootstrap p; ties keep family_order_given; NaN p last",
        "p_rule": "min(1, 2 * share of finite bootstrap values <= bound)",
        "contrasts": contrasts,
    }


def weighted_mean(values, w, mask) -> float:
    ww = np.asarray(w, dtype=np.float64) * mask
    den = ww.sum()
    if den == 0:
        return float("nan")
    return float((ww * values).sum() / den)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_against_manifest(table: Table, manifest: dict, partition: str, require_good: bool) -> dict:
    res = {
        "n_rows": len(table), "n_not_in_manifest": 0, "n_label_mismatch": 0,
        "n_eyeq_mismatch": 0, "n_partition_mismatch": 0,
        "examples": {"not_in_manifest": [], "label": [], "eyeq": [], "partition": []},
    }
    if require_good:
        res["n_quality_not_good"] = 0
        res["examples"]["quality_not_good"] = []

    def add(kind, key, name):
        res[key] += 1
        if len(res["examples"][kind]) < MAX_EXAMPLES:
            res["examples"][kind].append(name)

    for i, name in enumerate(table.image):
        row = manifest.get(name)
        if row is None:
            add("not_in_manifest", "n_not_in_manifest", name)
            continue
        try:
            ref = parse_binary(row["referable"])
        except ValueError:
            ref = None
        if ref != int(table.label[i]):
            add("label", "n_label_mismatch", name)
        quality = norm_str(row["quality"])
        if quality != table.eyeq[i]:
            add("eyeq", "n_eyeq_mismatch", name)
        if row["partition"].strip() != partition:
            add("partition", "n_partition_mismatch", name)
        if require_good and quality != "Good":
            add("quality_not_good", "n_quality_not_good", name)
    return res


def align_to(reference: Table, other: Table) -> tuple[Table, dict]:
    """Reorder ``other`` to the image order of ``reference`` and compare metadata."""
    pos = {name: i for i, name in enumerate(other.image)}
    same_set = set(pos) == set(reference.image) and len(pos) == len(reference.image)
    info = {
        "same_image_set": bool(same_set),
        "same_order": bool(other.image == reference.image),
        "n_reference": len(reference), "n_other": len(other),
    }
    if not same_set:
        info.update(
            n_missing_in_other=len(set(reference.image) - set(pos)),
            n_extra_in_other=len(set(pos) - set(reference.image)),
        )
        return other, info
    aligned = other.take([pos[n] for n in reference.image])
    info["n_label_diff"] = int((aligned.label != reference.label).sum())
    info["n_eyeq_diff"] = int((aligned.eyeq != reference.eyeq).sum())
    info["n_predicted_stratum_diff"] = int((aligned.pred != reference.pred).sum())
    info["n_cluster_diff"] = int(sum(a != b for a, b in zip(aligned.cluster, reference.cluster)))
    return aligned, info


def image_stem(name: str) -> str:
    """File name without directory and without its last extension."""
    base = name.strip().replace("\\", "/").rsplit("/", 1)[-1]
    stem, dot, ext = base.rpartition(".")
    return stem if dot and stem else base


def read_messidor_grades(path: Path) -> dict:
    """Read the Messidor-2 grades CSV keyed by image stem.

    Returns {"rows": {stem: {"grade": float, "gradable": int|None}},
    "n_rows", "n_duplicate_stems", "n_unparsable_gradable", "n_unparsable_grade"}.
    """
    cols = ("image_id", "adjudicated_dr_grade", "adjudicated_dme", "adjudicated_gradable")
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = [h.strip() for h in (reader.fieldnames or [])]
        reader.fieldnames = header
        missing = [c for c in cols if c not in header]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        rows: dict = {}
        n_rows = dup = bad_g = bad_grade = 0
        for row in reader:
            n_rows += 1
            stem = image_stem(row["image_id"])
            try:
                gradable = parse_binary(row["adjudicated_gradable"])
            except ValueError:
                gradable = None
                bad_g += 1
            try:
                grade = parse_float(row["adjudicated_dr_grade"])
            except ValueError:
                grade = float("nan")
            if gradable == 1 and not math.isfinite(grade):
                bad_grade += 1
            if stem in rows:
                dup += 1
            rows[stem] = {"grade": grade, "gradable": gradable}
    return {"rows": rows, "n_rows": n_rows, "n_duplicate_stems": dup,
            "n_unparsable_gradable": bad_g, "n_unparsable_grade_gradable": bad_grade}


def check_messidor_labels(table: Table, grades: dict, expected_ungradable: int = 4) -> dict:
    """Compare a Messidor-2 prediction table with the adjudicated grades."""
    rows = grades["rows"]
    gradable = {s for s, r in rows.items() if r["gradable"] == 1}
    ungradable = {s for s, r in rows.items() if r["gradable"] != 1}
    pred = set(table.image)
    missing = sorted(gradable - pred)
    extra = sorted(pred - set(rows))
    ung_in = sorted(pred & ungradable)
    label_bad = []
    for i, name in enumerate(table.image):
        r = rows.get(name)
        if r is None or r["gradable"] != 1:
            continue
        g = r["grade"]
        expected = int(g >= 2) if math.isfinite(g) else None
        if expected != int(table.label[i]):
            label_bad.append(name)
    n_eyeq_nonempty = int(sum(1 for e in table.eyeq if e != ""))
    return {
        "n_rows": len(table), "n_grades_rows": grades["n_rows"],
        "n_gradable": len(gradable), "n_not_gradable": len(ungradable),
        "n_not_gradable_expected": expected_ungradable,
        "n_not_gradable_ok": len(ungradable) == expected_ungradable,
        "n_duplicate_stems_in_grades": grades["n_duplicate_stems"],
        "n_unparsable_gradable": grades["n_unparsable_gradable"],
        "n_unparsable_grade_gradable": grades["n_unparsable_grade_gradable"],
        "set_equals_gradable": bool(pred == gradable),
        "n_gradable_missing_from_predictions": len(missing),
        "n_predictions_not_in_grades": len(extra),
        "n_not_gradable_in_predictions": len(ung_in),
        "n_label_mismatch": len(label_bad),
        "n_eyeq_nonempty": n_eyeq_nonempty,
        "examples": {
            "missing": missing[:MAX_EXAMPLES], "not_in_grades": extra[:MAX_EXAMPLES],
            "not_gradable_in_predictions": ung_in[:MAX_EXAMPLES], "label": label_bad[:MAX_EXAMPLES],
        },
    }


def overall_set_summary(in0, in1, y) -> dict:
    """Coverage, coverage by class, set size and missed-referable rate on all images."""
    y = np.asarray(y)
    covered = np.where(y == 1, in1, in0)
    size = in0.astype(np.int64) + in1.astype(np.int64)
    missed = (in0 & ~in1)[y == 1]
    out = {
        "n": int(y.shape[0]),
        "coverage": float(covered.mean()) if y.shape[0] else float("nan"),
        "coverage_by_class": {}, "n_by_class": {},
        "mean_set_size": float(size.mean()) if y.shape[0] else float("nan"),
        "set_size_counts": {str(k): int((size == k).sum()) for k in (0, 1, 2)},
        "missed_referable_rate": float(missed.mean()) if missed.shape[0] else float("nan"),
        "n_referable": int(missed.shape[0]),
    }
    for c in (0, 1):
        mc = y == c
        out["coverage_by_class"][str(c)] = float(covered[mc].mean()) if mc.any() else float("nan")
        out["n_by_class"][str(c)] = int(mc.sum())
    return out


def max_abs_diff(a, b) -> float | None:
    if b is None:
        return None
    d = np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))
    if d.size == 0:
        return None
    n_nan = int(np.isnan(d).sum())
    if n_nan == d.size:
        return float("nan")
    return float(np.nanmax(d))


def stratum_masks(eyeq) -> dict:
    eyeq = np.asarray(eyeq, dtype=object)
    m = {g: eyeq == g for g in EYEQ_STRATA}
    m["all"] = np.ones(eyeq.shape[0], dtype=bool)
    m["with_eyeq"] = m["Good"] | m["Usable"] | m["Reject"]
    m["low"] = m["Usable"] | m["Reject"]
    return m


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


def sanitize(obj):
    """Make an object JSON-safe: NaN -> null, +/-inf -> "inf"/"-inf"."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f
    return obj


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def load_tables(pred_dir: Path) -> tuple[dict, dict]:
    tables: dict[str, dict[str, Table]] = {}
    missing_synth: dict[str, list[str]] = {}
    for r in REGIMES:
        tables[r] = {}
        for t in CORE_TABLES:
            path = pred_dir / f"{r}__{t}.csv"
            if not path.exists():
                raise FileNotFoundError(path)
            tables[r][t] = Table.read(path)
            log(f"read {path.name}: {len(tables[r][t])} rows, {tables[r][t].logits.shape[1]} members")
        for t in SYNTH_TABLES:
            path = pred_dir / f"{r}__{t}.csv"
            if path.exists():
                tables[r][t] = Table.read(path)
                log(f"read {path.name}: {len(tables[r][t])} rows")
            else:
                missing_synth.setdefault(r, []).append(path.name)
    return tables, missing_synth


def run_messidor(pred_dir: Path, grades_path: Path | None, state: dict, n_boot: int, seed: int) -> dict:
    """External test on Messidor-2 with the calib_T temperature and calib_C thresholds."""
    files = {r: pred_dir / f"{r}__messidor2.csv" for r in REGIMES}
    if grades_path is None:
        log("messidor2: --messidor-grades not given, skipped")
        return {"skipped": True, "note": "--messidor-grades not given"}
    missing = [p.name for p in files.values() if not p.exists()]
    if missing:
        log(f"messidor2: files missing {missing}, skipped")
        return {"skipped": True, "note": f"prediction files missing: {missing}"}
    grades = read_messidor_grades(Path(grades_path))
    tabs = {r: Table.read(files[r]) for r in REGIMES}
    for r in REGIMES:
        log(f"read {files[r].name}: {len(tabs[r])} rows")
    label_checks = {r: check_messidor_labels(tabs[r], grades) for r in REGIMES}
    alignment = {}
    ref = tabs["a"]
    for r in ("b", "c"):
        aligned, info = align_to(ref, tabs[r])
        alignment[r] = info
        if not info["same_image_set"]:
            raise ValueError(f"messidor2: regime {r} image set differs from regime a")
        tabs[r] = aligned
    y = ref.label
    out: dict = {
        "skipped": False, "grades_file": str(grades_path),
        "label_checks": label_checks, "alignment_vs_a": alignment,
        "regimes": {},
    }
    p_m: dict = {}
    covered: dict = {}
    for r in REGIMES:
        T = state[r]["T"]
        p = ensemble_prob(tabs[r].logits, T)
        p_m[r] = p
        cov_block = {}
        covered[r] = {}
        for method in ("marginal", "mondrian_pred"):
            cal = state[r]["cals"][method]
            in0, in1 = predict_sets(cal, p, ref.eyeq, ref.pred)
            cov_block[method] = overall_set_summary(in0, in1, y)
            covered[r][method] = np.where(y == 1, in1, in0).astype(np.float64)
        out["regimes"][r] = {
            "temperature_T": T,
            "max_abs_diff_p_temperature": max_abs_diff(p, tabs[r].extra.get("p_temperature")),
            "auc": {"auc": auc(p, y), "n": int(y.shape[0]), "n_pos": int((y == 1).sum())},
            "conformal": cov_block,
        }

    codes, cl_names = encode_clusters(ref.cluster)
    all_idx = np.arange(len(ref), dtype=np.int64)
    ones = np.ones(len(ref), dtype=np.float64)

    def stats(w) -> dict:
        idx = expand(all_idx, w)
        res: dict[str, float] = {}
        a_ = {r: auc(p_m[r][idx], y[idx]) for r in REGIMES}
        for r in REGIMES:
            res[f"messidor2/auc/{r}"] = a_[r]
        res["messidor2/auc_diff/b_minus_a"] = a_["b"] - a_["a"]
        res["messidor2/auc_diff/c_minus_a"] = a_["c"] - a_["a"]
        res["messidor2/auc_diff/c_minus_b"] = a_["c"] - a_["b"]
        for r in REGIMES:
            for method in ("marginal", "mondrian_pred"):
                res[f"messidor2/coverage/{r}/{method}"] = weighted_mean(covered[r][method], w, ones)
        return res

    log(f"messidor2 bootstrap: {n_boot} resamples of {len(cl_names)} clusters ({len(ref)} images)")
    point, names, draws = run_bootstrap(stats, codes, len(cl_names), n_boot, seed, "messidor2")
    intervals = percentile_intervals(point, names, draws)
    for r in REGIMES:
        out["regimes"][r]["intervals"] = {
            k: v for k, v in intervals.items()
            if k == f"messidor2/auc/{r}" or k.startswith(f"messidor2/coverage/{r}/")
        }
    out["auc_diff_intervals"] = {k: v for k, v in intervals.items() if k.startswith("messidor2/auc_diff/")}
    out["bootstrap"] = {
        "n_boot": n_boot, "seed": seed, "n_clusters": len(cl_names), "n_images": len(ref),
        "interval": "percentile 2.5-97.5",
        "note": "own rng seeded with --seed, independent of the test bootstrap",
        "intervals": intervals,
    }
    return out


def run(pred_dir: Path, manifest_path: Path, n_boot: int, seed: int, alpha: float,
        messidor_grades: Path | None = None) -> dict:
    t_start = time.time()
    tables, missing_synth = load_tables(pred_dir)
    manifest = read_manifest(manifest_path)
    log(f"manifest: {len(manifest)} rows")

    # --- manifest checks ----------------------------------------------------
    manifest_checks: dict = {}
    for r in REGIMES:
        manifest_checks[r] = {}
        for t in CORE_TABLES:
            manifest_checks[r][t] = check_against_manifest(tables[r][t], manifest, t, False)
        for t in SYNTH_TABLES:
            if t in tables[r]:
                manifest_checks[r][t] = check_against_manifest(tables[r][t], manifest, "test", True)

    # --- alignment of test across regimes -----------------------------------
    consistency: dict = {"test_alignment_vs_a": {}, "synthetic": {}}
    ref_test = tables["a"]["test"]
    for r in ("b", "c"):
        aligned, info = align_to(ref_test, tables[r]["test"])
        consistency["test_alignment_vs_a"][r] = info
        if not info["same_image_set"]:
            raise ValueError(f"regime {r}: test image set differs from regime a")
        tables[r]["test"] = aligned
    test_pos = {n: i for i, n in enumerate(ref_test.image)}

    # --- synthetic alignment ------------------------------------------------
    have_synth = all(all(t in tables[r] for t in SYNTH_TABLES) for r in REGIMES)
    synth_ref = None
    if have_synth:
        synth_ref = tables["a"][SYNTH_TABLES[0]]
        for r in REGIMES:
            consistency["synthetic"][r] = {}
            for t in SYNTH_TABLES:
                if r == "a" and t == SYNTH_TABLES[0]:
                    continue
                aligned, info = align_to(synth_ref, tables[r][t])
                consistency["synthetic"][r][t] = info
                if not info["same_image_set"]:
                    raise ValueError(f"{r}__{t}: image set differs from a__{SYNTH_TABLES[0]}")
                tables[r][t] = aligned
        not_in_test = [n for n in synth_ref.image if n not in test_pos]
        consistency["synthetic"]["n_images"] = len(synth_ref)
        consistency["synthetic"]["n_not_in_test"] = len(not_in_test)
        if not_in_test:
            raise ValueError(f"{len(not_in_test)} synthetic images are not in the test file")
        synth_test_idx = np.array([test_pos[n] for n in synth_ref.image], dtype=np.int64)
        consistency["synthetic"]["n_test_eyeq_not_good"] = int((ref_test.eyeq[synth_test_idx] != "Good").sum())
        consistency["synthetic"]["n_cluster_diff_vs_test"] = int(
            sum(synth_ref.cluster[i] != ref_test.cluster[j] for i, j in enumerate(synth_test_idx))
        )
        consistency["synthetic"]["n_label_diff_vs_test"] = int((synth_ref.label != ref_test.label[synth_test_idx]).sum())
    else:
        consistency["synthetic"]["missing_files"] = missing_synth
        log("synthetic files missing: synthetic Spearman skipped")

    y_test = ref_test.label
    masks = stratum_masks(ref_test.eyeq)
    with_eyeq = masks["with_eyeq"]
    ordinal = np.array([ORDINAL.get(g, -1) for g in ref_test.eyeq], dtype=np.float64)

    # --- per-regime computations --------------------------------------------
    regimes_out: dict = {}
    state: dict = {}
    for r in REGIMES:
        log(f"regime {r}: fitting temperature")
        tt = tables[r]
        fit = fit_temperature(tt["calib_T"].logits, tt["calib_T"].label)
        T = fit["T"]
        p = {t: ensemble_prob(tt[t].logits, T) for t in tt}
        p_raw_test = ensemble_prob(tt["test"].logits, 1.0)
        unc_test = uncertainty(tt["test"].logits, T)
        ex = tt["test"].extra
        temp_out = dict(fit)
        temp_out["max_abs_diff_p_temperature_test"] = max_abs_diff(p["test"], ex.get("p_temperature"))
        temp_out["max_abs_diff_p_raw_test"] = max_abs_diff(p_raw_test, ex.get("p_raw"))
        unc_out = {
            f"max_abs_diff_{k}_test": max_abs_diff(unc_test[k], ex.get(k))
            for k in ("total", "aleatoric", "epistemic")
        }

        auc_out = {}
        for s in AUC_STRATA:
            m = masks[s]
            auc_out[s] = {
                "auc": auc(p["test"][m], y_test[m]),
                "n": int(m.sum()), "n_pos": int((y_test[m] == 1).sum()),
            }

        conf_out = {}
        covered = {}
        cals = {}
        cc = tt["calib_C"]
        for method in CONFORMAL_METHODS:
            cal = calibrate_conformal(method, p["calib_C"], cc.label, cc.eyeq, cc.pred, alpha)
            cals[method] = cal
            in0, in1 = predict_sets(cal, p["test"], ref_test.eyeq, ref_test.pred)
            summ = conformal_summary(in0, in1, y_test, masks)
            conf_out[method] = {"thresholds": cal["thresholds"], "n_calib": cal["n_calib"], **summ}
            covered[method] = np.where(y_test == 1, in1, in0).astype(np.float64)

        epi = unc_test["epistemic"]
        ale = unc_test["aleatoric"]
        rho_e = spearman(epi[with_eyeq], ordinal[with_eyeq])
        rho_a = spearman(ale[with_eyeq], ordinal[with_eyeq])
        h2 = {
            "rho_epistemic_eyeq": rho_e, "rho_aleatoric_eyeq": rho_a,
            "rho_diff_epistemic_minus_aleatoric": rho_e - rho_a,
            "n_with_eyeq": int(with_eyeq.sum()),
        }
        synth_epi = None
        if have_synth:
            synth_epi = np.concatenate(
                [uncertainty(tt[t].logits, T)["epistemic"] for t in SYNTH_TABLES]
            )
            ns = len(synth_ref)
            levels = np.repeat(np.arange(len(SYNTH_TABLES), dtype=np.float64), ns)
            h2["rho_synthetic_epistemic_level"] = spearman(synth_epi, levels)
            h2["n_synthetic_pairs"] = int(synth_epi.shape[0])
            h2["mean_epistemic_by_level"] = {
                lvl: float(synth_epi[k * ns:(k + 1) * ns].mean()) for k, lvl in enumerate(SYNTH_LEVELS)
            }

        regimes_out[r] = {
            "temperature": temp_out, "uncertainty_check": unc_out, "auc": auc_out,
            "conformal": conf_out, "h2": h2,
        }
        state[r] = {"p": p["test"], "epi": epi, "ale": ale, "covered": covered,
                    "synth_epi": synth_epi, "T": T, "cals": cals}
        log(f"regime {r}: T = {T:.6g}")

    h1 = {}
    for r in ("b", "c"):
        h1[f"{r}_minus_a"] = {
            s: regimes_out[r]["auc"][s]["auc"] - regimes_out["a"]["auc"][s]["auc"] for s in ("low", "Good")
        }

    # --- bootstrap ------------------------------------------------------------
    codes, cluster_names = encode_clusters(ref_test.cluster)
    n_clusters = len(cluster_names)
    sub = {s: np.flatnonzero(masks[s]) for s in AUC_STRATA}
    eyeq_idx = np.flatnonzero(with_eyeq)
    reject_mask = masks["Reject"].astype(np.float64)
    if have_synth:
        ns = len(synth_ref)
        synth_levels = np.repeat(np.arange(len(SYNTH_TABLES), dtype=np.float64), ns)
        synth_stack_idx = np.arange(len(SYNTH_TABLES) * ns, dtype=np.int64)
        synth_stack_test = np.tile(synth_test_idx, len(SYNTH_TABLES))

    def boot_stats(w) -> dict:
        out: dict[str, float] = {}
        aucs: dict[tuple, float] = {}
        for r in REGIMES:
            pr = state[r]["p"]
            for s in AUC_STRATA:
                idx = expand(sub[s], w)
                aucs[(r, s)] = auc(pr[idx], y_test[idx])
                out[f"auc/{r}/{s}"] = aucs[(r, s)]
            for method in BOOT_COVERAGE_METHODS:
                out[f"coverage_reject/{r}/{method}"] = weighted_mean(state[r]["covered"][method], w, reject_mask)
        for r in ("b", "c"):
            for s in ("low", "Good"):
                out[f"h1/{r}_minus_a/{s}"] = aucs[(r, s)] - aucs[("a", s)]
        idx = expand(eyeq_idx, w)
        o = ordinal[idx]
        re_ = spearman(state["c"]["epi"][idx], o)
        ra_ = spearman(state["c"]["ale"][idx], o)
        out["h2/c/rho_epistemic_eyeq"] = re_
        out["h2/c/rho_aleatoric_eyeq"] = ra_
        out["h2/c/rho_diff_epistemic_minus_aleatoric"] = re_ - ra_
        if have_synth:
            ws = np.asarray(w)[synth_stack_test]
            sidx = np.repeat(synth_stack_idx, ws)
            out["h2/c/rho_synthetic_epistemic_level"] = spearman(state["c"]["synth_epi"][sidx], synth_levels[sidx])
        return out

    log(f"bootstrap: {n_boot} resamples of {n_clusters} clusters ({len(ref_test)} test images)")
    point, names, draws = run_bootstrap(boot_stats, codes, n_clusters, n_boot, seed, "test")
    intervals = percentile_intervals(point, names, draws)

    # --- Holm on confidence levels, H2 of regime c ----------------------------
    holm_names = [
        "h2/c/rho_epistemic_eyeq",
        "h2/c/rho_synthetic_epistemic_level",
        "h2/c/rho_diff_epistemic_minus_aleatoric",
    ]
    col = {k: j for j, k in enumerate(names)}
    available = [k for k in holm_names if k in col]
    holm = holm_lower_limit({k: draws[:, col[k]] for k in available}, available, alpha=0.05, bound=0.0)
    for k in available:
        holm["contrasts"][k]["estimate"] = point[k]
    if len(available) < len(holm_names):
        holm["note"] = (f"family reduced to m = {len(available)}: missing "
                        f"{[k for k in holm_names if k not in col]} (synthetic files absent)")

    # --- Messidor-2 -----------------------------------------------------------
    messidor = run_messidor(pred_dir, messidor_grades, state, n_boot, seed)
    if "bootstrap" in messidor:
        intervals.update(messidor["bootstrap"]["intervals"])

    return {
        "meta": {
            "script": "scripts/verify_phase4.py",
            "predictions": str(pred_dir), "manifest": str(manifest_path),
            "alpha": alpha, "n_boot": n_boot, "seed": seed,
            "numpy_version": np.__version__, "python_version": sys.version.split()[0],
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "runtime_seconds": None,
            "json_conventions": "NaN -> null; +inf -> \"inf\" (e.g. LAC threshold when k > n)",
        },
        "manifest_checks": manifest_checks,
        "consistency": consistency,
        "regimes": regimes_out,
        "h1": h1,
        "bootstrap": {
            "n_boot": n_boot, "seed": seed, "n_clusters": n_clusters,
            "n_test_images": len(ref_test), "interval": "percentile 2.5-97.5",
            "intervals": intervals,
        },
        "holm_h2_c": holm,
        "messidor2": messidor,
        "_t_start": t_start,
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--predictions", required=True, type=Path, help="directory with {regime}__{table}.csv")
    ap.add_argument("--manifest", required=True, type=Path, help="manifest CSV")
    ap.add_argument("--output", required=True, type=Path, help="output JSON file")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--messidor-grades", type=Path, default=None,
                    help="Messidor-2 adjudicated grades CSV (optional; enables the external test)")
    args = ap.parse_args(argv)
    if args.n_boot < 1:
        ap.error("--n-boot must be >= 1")
    if not (0.0 < args.alpha < 1.0):
        ap.error("--alpha must be in (0, 1)")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    res = run(args.predictions, args.manifest, args.n_boot, args.seed, args.alpha, args.messidor_grades)
    res["meta"]["runtime_seconds"] = round(time.time() - res.pop("_t_start"), 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(sanitize(res), fh, indent=2, allow_nan=False)
    log(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
