#!/usr/bin/env python
"""Independent verification of H4 (APTOS 2019, external data).

Written from the H4 specification (analysis plan, section 7) without using
the original evaluation code. It depends only on the standard library, numpy
and the author's own independent phase-4 verifier (``verify_phase4.py`` in the
same directory), from which it reuses the temperature fit, ranks, quantiles and
LAC rank rule.

Steps:

1. Fit the temperature of regime (c) on ``c__calib_T.csv``; recompute the
   ensemble probability of calib_C and APTOS images from the member logits.
2. Calibrate two LAC variants (alpha = 0.10) on calib_C: Mondrian by predicted
   stratum, and Mondrian by predicted stratum x true class. A cell with n < 9
   gets an infinite threshold (the class is always included).
3. Main analysis (calib_C thresholds, no recalibration on APTOS): in the
   predicted Reject and Usable strata, missed referables (referable images
   whose set is exactly {0}) per variant, paired difference (x_class -
   stratum) and a 95 % percentile interval from a bootstrap of the resampling
   units (duplicate components, or single images as sensitivity) of the
   images in that stratum.
4. Local recalibration: APTOS is split into halves keeping units together
   (units sorted by name, permuted with ``numpy.random.default_rng(20261112)``,
   walked in that order; a unit goes to calibration while the cumulative
   number of images does not exceed floor(n / 2), the rest is evaluation).
   Both variants are recalibrated on the calibration half and evaluated on the
   other half, with the bootstrap on the evaluation half (calibration fixed).

The pipeline columns ``p_temperature``, ``half``, ``set_lac_mondrian_pred`` and
``set_lac_mondrian_pred_x_class`` are used only for side-by-side checks.

Usage::

    python scripts/verify_h4.py --aptos FILE --calib-dir DIR --components FILE \
        --output FILE.json [--n-boot 2000] [--seed 777]
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

_VP_PATH = Path(__file__).resolve().parent / "verify_phase4.py"
_spec = importlib.util.spec_from_file_location("verify_phase4", _VP_PATH)
vp = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("verify_phase4", vp)
_spec.loader.exec_module(vp)

PRED_STRATA = ("Good", "Usable", "Reject")
CI_STRATA = ("Reject", "Usable")
VARIANTS = ("mondrian_pred", "mondrian_pred_x_class")
SET_COLUMNS = {"mondrian_pred": "set_lac_mondrian_pred",
               "mondrian_pred_x_class": "set_lac_mondrian_pred_x_class"}
SPLIT_SEED = 20261112
MIN_CELL = 9
MIN_REFERABLE_CONFIRMATORY = 30
LOGIT_RE = re.compile(r"^logit_member(\d+)$")
APTOS_REQUIRED = ("image", "diagnosis", "label", "predicted_stratum")


def log(msg: str) -> None:
    print(f"[verify_h4 {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def read_aptos(path: Path) -> dict:
    """Read the APTOS prediction table.

    Rows whose logits cannot be parsed or are not finite are excluded from all
    analyses and counted (by ``status``). Pipeline columns are kept apart.
    """
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = [h.strip() for h in (reader.fieldnames or [])]
        reader.fieldnames = header
        missing = [c for c in APTOS_REQUIRED if c not in header]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        numbered = [(int(m.group(1)), h) for h in header if (m := LOGIT_RE.match(h))]
        logit_cols = [h for _, h in sorted(numbered)]
        if not logit_cols:
            raise ValueError(f"{path}: no logit_member* columns")
        image, diagnosis, label, pred, logits = [], [], [], [], []
        p_temp, half, sets = [], [], {v: [] for v in VARIANTS}
        status_all, status_excluded = Counter(), Counter()
        excluded = []
        n_rows = 0
        for row in reader:
            n_rows += 1
            status = (row.get("status") or "").strip()
            status_all[status] += 1
            try:
                lg = [float(row[c]) for c in logit_cols]
                if not all(math.isfinite(x) for x in lg):
                    raise ValueError
            except (TypeError, ValueError):
                status_excluded[status] += 1
                excluded.append(row["image"].strip())
                continue
            image.append(row["image"].strip())
            diagnosis.append(vp.parse_float(row["diagnosis"]))
            label.append(vp.parse_binary(row["label"]))
            pred.append(vp.norm_str(row["predicted_stratum"]))
            logits.append(lg)
            p_temp.append(vp.parse_float(row.get("p_temperature")) if "p_temperature" in header else float("nan"))
            half.append((row.get("half") or "").strip() if "half" in header else None)
            for v, c in SET_COLUMNS.items():
                sets[v].append(row.get(c) if c in header else None)
    if len(set(image)) != len(image):
        raise ValueError(f"{path}: duplicated image names")
    return {
        "image": image,
        "diagnosis": np.asarray(diagnosis, dtype=np.float64),
        "label": np.asarray(label, dtype=np.int64),
        "pred": np.asarray(pred, dtype=object),
        "logits": np.asarray(logits, dtype=np.float64).reshape(len(image), len(logit_cols)),
        "p_temperature": np.asarray(p_temp, dtype=np.float64) if "p_temperature" in header else None,
        "half": half if "half" in header else None,
        "sets_raw": {v: (sets[v] if SET_COLUMNS[v] in header else None) for v in VARIANTS},
        "info": {
            "n_rows": n_rows, "n_used": len(image), "n_excluded_unparsable_logits": len(excluded),
            "excluded_examples": excluded[:10], "n_members": len(logit_cols),
            "status_counts": dict(status_all), "status_counts_excluded": dict(status_excluded),
        },
    }


def read_components(path: Path) -> dict[str, str]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = [h.strip() for h in (reader.fieldnames or [])]
        reader.fieldnames = header
        for c in ("image", "component"):
            if c not in header:
                raise ValueError(f"{path}: missing column {c}")
        out: dict[str, str] = {}
        dups = 0
        for row in reader:
            k = row["image"].strip()
            if k in out:
                dups += 1
            out[k] = row["component"].strip()
    if dups:
        raise ValueError(f"{path}: {dups} duplicated images")
    return out


def check_components(images, comp: dict) -> dict:
    s_img, s_comp = set(images), set(comp)
    missing = sorted(s_img - s_comp)
    extra = sorted(s_comp - s_img)
    used = [comp[i] for i in images if i in comp]
    sizes = Counter(used)
    hist = Counter(sizes.values())
    return {
        "covers_exactly": not missing and not extra,
        "n_images_aptos": len(s_img), "n_images_components_file": len(s_comp),
        "n_aptos_missing_from_components": len(missing), "missing_examples": missing[:10],
        "n_components_file_not_in_aptos": len(extra), "extra_examples": extra[:10],
        "n_components": len(sizes), "max_component_size": max(sizes.values()) if sizes else 0,
        "component_size_histogram": {str(k): v for k, v in sorted(hist.items())},
        "missing_handling": "images missing from the components file are their own unit",
    }


SET_VOCABULARY = {"": frozenset(), "0": frozenset({0}), "1": frozenset({1}), "01": frozenset({0, 1})}


def parse_set(raw: str | None):
    """Parse a set cell written by the pipeline's encode_sets: "" (empty set), "0", "1" or "01".

    Cells come
    from the csv module as text (no numeric conversion, no NA handling), the equivalent of reading
    with dtype=str and keep_default_na=False. Only the four values of the vocabulary are accepted.

    Returns (frozenset or None, kind) with kind in {'empty', 'ok', 'unparsable'}; the empty cell is
    the empty set, reported with kind 'empty' so that it is still counted separately.
    """
    if not isinstance(raw, str) or raw not in SET_VOCABULARY:
        return None, "unparsable"
    return SET_VOCABULARY[raw], ("empty" if raw == "" else "ok")


# ---------------------------------------------------------------------------
# Conformal
# ---------------------------------------------------------------------------


def cell_threshold(scores, alpha: float, min_n: int = MIN_CELL) -> float:
    """LAC threshold with the exact rank rule; n < min_n gives +inf."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape[0] < min_n:
        return float("inf")
    return vp.lac_threshold(scores, alpha)


def calibrate(variant: str, p, y, pred, alpha: float, min_n: int = MIN_CELL) -> dict:
    """Thresholds of one Mondrian variant over predicted strata (x class)."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y)
    pred = np.asarray(pred, dtype=object)
    s = vp.true_class_score(p, y)
    thr, n = {}, {}
    strata = sorted(set(PRED_STRATA) | {str(v) for v in pred if v != ""})
    for g in strata:
        if variant == "mondrian_pred":
            m = pred == g
            thr[g] = cell_threshold(s[m], alpha, min_n)
            n[g] = int(m.sum())
        elif variant == "mondrian_pred_x_class":
            for c in (0, 1):
                m = (pred == g) & (y == c)
                thr[f"{g}|{c}"] = cell_threshold(s[m], alpha, min_n)
                n[f"{g}|{c}"] = int(m.sum())
        else:
            raise ValueError(variant)
    return {"variant": variant, "thresholds": thr, "n_calib": n, "min_n": min_n,
            "rank_rule": "k = ceil((n+1)(1-alpha)); k > n or n < min_n -> +inf"}


def predict(cal: dict, p, pred):
    """(in0, in1) membership; a stratum without a threshold gets the full set."""
    p = np.asarray(p, dtype=np.float64)
    pred = np.asarray(pred, dtype=object)
    t0 = np.full(p.shape[0], np.inf)
    t1 = np.full(p.shape[0], np.inf)
    thr = cal["thresholds"]
    for i, g in enumerate(pred):
        if cal["variant"] == "mondrian_pred":
            t = thr.get(g, math.inf)
            t0[i] = t1[i] = t
        else:
            t0[i] = thr.get(f"{g}|0", math.inf)
            t1[i] = thr.get(f"{g}|1", math.inf)
    return vp.class_score(p, 0) <= t0, vp.class_score(p, 1) <= t1


# ---------------------------------------------------------------------------
# Halves and bootstrap
# ---------------------------------------------------------------------------


def split_halves(units, seed: int = SPLIT_SEED) -> dict:
    """Preregistered split: sort unit names, permute, fill calibration greedily.

    ``units`` is the unit label of every image. Units are sorted by name,
    permuted with ``default_rng(seed).permutation``, and walked in that order;
    a unit goes to calibration while the cumulative number of images stays
    <= floor(n / 2). At the first unit that would exceed it, the walk stops and
    that unit and all later ones go to evaluation.
    Returns {"is_calib": bool array per image, "n_calib", "n_eval", ...}.
    """
    units = list(units)
    n = len(units)
    half = n // 2
    sizes = Counter(units)
    names = sorted(sizes)
    order = np.random.default_rng(seed).permutation(len(names))
    calib_units = set()
    total = 0
    for j in order:
        u = names[j]
        if total + sizes[u] > half:
            break
        calib_units.add(u)
        total += sizes[u]
    is_calib = np.array([u in calib_units for u in units], dtype=bool)
    return {
        "is_calib": is_calib, "n_images": n, "floor_half": half,
        "n_calib": int(is_calib.sum()), "n_eval": int((~is_calib).sum()),
        "n_units_calib": len(calib_units), "n_units_eval": len(names) - len(calib_units),
        "rule": "units sorted by name, default_rng(seed).permutation, walk; stop at first unit "
                "that would exceed floor(n/2)",
        "seed": seed,
    }


def missed_rates(w, ref, missed_s, missed_x):
    den = float((w * ref).sum())
    if den == 0:
        return float("nan"), float("nan")
    return float((w * ref * missed_s).sum() / den), float((w * ref * missed_x).sum() / den)


def stratum_bootstrap(units, ref, missed_s, missed_x, n_boot: int, seed: int,
                      return_draws: bool = False) -> dict:
    """Bootstrap of the units of the images of one stratum.

    All arrays are restricted to the stratum. Units are drawn with replacement
    (as many draws as distinct units); each image enters with the multiplicity
    of its unit. Statistic: missed-referable rate per variant and their
    difference (x_class - stratum); the number of referables varies.
    """
    codes, names = vp.encode_clusters(list(units))
    ref = np.asarray(ref, dtype=np.float64)
    ms = np.asarray(missed_s, dtype=np.float64)
    mx = np.asarray(missed_x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    k = len(names)
    draws = np.full((n_boot, 3), np.nan)
    for b in range(n_boot):
        if k == 0:
            break
        w, _ = vp.resample_weights(rng, codes, k)
        rs, rx = missed_rates(w, ref, ms, mx)
        draws[b] = (rs, rx, rx - rs)
    out = {}
    for j, key in enumerate(("rate_stratum", "rate_x_class", "diff_x_class_minus_stratum")):
        col = draws[:, j]
        out[key] = {"lo": vp.quantile(col, 0.025), "hi": vp.quantile(col, 0.975),
                    "n_valid": int(np.isfinite(col).sum())}
    out["n_units"] = k
    out["n_boot"] = n_boot
    out["seed"] = seed
    if return_draws:
        out["_draws"] = draws
    return out


# ---------------------------------------------------------------------------
# Evaluation of one set of thresholds on a set of images
# ---------------------------------------------------------------------------


def evaluate(cals: dict, p, y, pred, units, n_boot: int, seed: int) -> dict:
    """Missed referables, coverage and set sizes of both variants, with CIs."""
    y = np.asarray(y)
    pred = np.asarray(pred, dtype=object)
    units = np.asarray(units, dtype=object)
    sets = {v: predict(cals[v], p, pred) for v in VARIANTS}
    missed = {v: (sets[v][0] & ~sets[v][1]) for v in VARIANTS}
    covered = {v: np.where(y == 1, sets[v][1], sets[v][0]) for v in VARIANTS}
    size = {v: sets[v][0].astype(int) + sets[v][1].astype(int) for v in VARIANTS}
    ref = y == 1

    def cov_block(mask):
        out = {"n": int(mask.sum())}
        for v in VARIANTS:
            out[v] = {
                "coverage": float(covered[v][mask].mean()) if mask.any() else float("nan"),
                "coverage_by_class": {
                    str(c): (float(covered[v][mask & (y == c)].mean()) if (mask & (y == c)).any() else float("nan"))
                    for c in (0, 1)},
                "mean_set_size": float(size[v][mask].mean()) if mask.any() else float("nan"),
                "fraction_full_sets": float((size[v][mask] == 2).mean()) if mask.any() else float("nan"),
                "fraction_empty_sets": float((size[v][mask] == 0).mean()) if mask.any() else float("nan"),
            }
        return out

    res = {"overall": cov_block(np.ones(y.shape[0], dtype=bool)), "strata": {}}
    for g in PRED_STRATA:
        m = pred == g
        mr = m & ref
        ms, mx = missed["mondrian_pred"], missed["mondrian_pred_x_class"]
        n_ref = int(mr.sum())
        block = {
            "n_images": int(m.sum()), "n_referable": n_ref, "n_non_referable": int((m & ~ref).sum()),
            "n_units": int(len(set(units[m]))),
            "n_missed": {"mondrian_pred": int((mr & ms).sum()), "mondrian_pred_x_class": int((mr & mx).sum())},
            "n_missed_both": int((mr & ms & mx).sum()),
            "n_missed_only_stratum": int((mr & ms & ~mx).sum()),
            "n_missed_only_x_class": int((mr & ~ms & mx).sum()),
            "n_missed_neither": int((mr & ~ms & ~mx).sum()),
        }
        rs = block["n_missed"]["mondrian_pred"] / n_ref if n_ref else float("nan")
        rx = block["n_missed"]["mondrian_pred_x_class"] / n_ref if n_ref else float("nan")
        block["missed_rate"] = {"mondrian_pred": rs, "mondrian_pred_x_class": rx}
        block["diff_x_class_minus_stratum"] = rx - rs
        block["coverage"] = cov_block(m)
        if g in CI_STRATA:
            log(f"bootstrap {g}: {block['n_units']} units, {n_boot} resamples")
            block["bootstrap"] = stratum_bootstrap(units[m], ref[m], ms[m], mx[m], n_boot, seed)
        res["strata"][g] = block
    res["_sets"] = sets
    return res


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def side_by_side_sets(raw_cells, sets) -> dict:
    """Compare pipeline set strings with own sets (in0, in1)."""
    if raw_cells is None:
        return {"present": False}
    in0, in1 = sets
    kinds = Counter()
    raw_counts = Counter((c or "").strip() for c in raw_cells)
    n_diff = n_diff_non_empty = 0
    examples = []
    for i, cell in enumerate(raw_cells):
        parsed, kind = parse_set(cell)
        kinds[kind] += 1
        mine = frozenset(c for c, inside in ((0, in0[i]), (1, in1[i])) if inside)
        if parsed is None:
            continue
        if parsed != mine:
            n_diff += 1
            if kind != "empty":
                n_diff_non_empty += 1
            if len(examples) < 10:
                examples.append({"index": i, "file": (cell or "").strip(), "mine": sorted(mine)})
    return {
        "present": True,
        "raw_value_counts": dict(raw_counts.most_common(20)),
        "n_distinct_raw_values": len(raw_counts),
        "parse_kinds": dict(kinds),
        "n_differ_empty_as_empty_set": n_diff,
        "n_differ_excluding_empty_cells": n_diff_non_empty,
        "examples": examples,
        "note": "empty cells are compared as the empty set and also counted separately",
    }


def side_by_side_half(file_half, is_calib) -> dict:
    """Cross-tab of the pipeline's half column against own split; mapped differences."""
    if file_half is None:
        return {"present": False}
    tab = Counter((h, "calib" if c else "eval") for h, c in zip(file_half, is_calib))
    values = sorted(set(file_half))

    def guess(v: str):
        s = v.lower()
        if "cal" in s:
            return "calib"
        if "eval" in s or "test" in s:
            return "eval"
        return None

    mapping = {v: guess(v) for v in values}
    if all(m is not None for m in mapping.values()):
        n_diff = sum(1 for h, c in zip(file_half, is_calib) if mapping[h] != ("calib" if c else "eval"))
    else:
        n_diff = None
    return {
        "present": True, "values": values,
        "crosstab_file_vs_mine": {f"{h}|{m}": n for (h, m), n in sorted(tab.items())},
        "mapping_used": mapping,
        "n_differ": n_diff,
        "note": "values containing 'cal' map to calib, 'eval'/'test' to eval; if any value is "
                "unmapped n_differ is null and only the cross-tab is reported",
    }


def run(args) -> dict:
    t0 = time.time()
    alpha = args.alpha
    calib_dir = Path(args.calib_dir)
    cal_T = vp.Table.read(calib_dir / "c__calib_T.csv")
    cal_C = vp.Table.read(calib_dir / "c__calib_C.csv")
    log(f"calib_T {len(cal_T)} rows, calib_C {len(cal_C)} rows")
    fit = vp.fit_temperature(cal_T.logits, cal_T.label)
    T = fit["T"]
    log(f"T = {T:.6g}")
    p_cal = vp.ensemble_prob(cal_C.logits, T)
    cal_checks = {
        "calib_C_max_abs_diff_p_temperature": vp.max_abs_diff(p_cal, cal_C.extra.get("p_temperature")),
        "calib_C_n_predicted_stratum_empty": int(sum(1 for v in cal_C.pred if v == "")),
    }
    calC = {v: calibrate(v, p_cal, cal_C.label, cal_C.pred, alpha) for v in VARIANTS}

    ap = read_aptos(Path(args.aptos))
    log(f"APTOS: {ap['info']['n_used']} images used of {ap['info']['n_rows']} rows")
    if ap["logits"].shape[1] != cal_C.logits.shape[1]:
        raise ValueError("number of members differs between APTOS and calib files")
    images = ap["image"]
    y = ap["label"]
    pred = ap["pred"]
    diag = ap["diagnosis"]
    exp_label = np.where(np.isfinite(diag), (diag >= 2).astype(int), -1)
    label_mismatch = [images[i] for i in np.flatnonzero(exp_label != y)]
    p = vp.ensemble_prob(ap["logits"], T)

    comp = read_components(Path(args.components))
    comp_check = check_components(images, comp)
    unit_component = [comp.get(i, f"__single__{i}") for i in images]
    unit_image = list(images)

    input_checks = {
        "aptos": dict(ap["info"]),
        "label_vs_diagnosis": {"n_mismatch": len(label_mismatch), "examples": label_mismatch[:10],
                               "n_diagnosis_missing": int((~np.isfinite(diag)).sum())},
        "predicted_stratum_counts": dict(Counter(pred.tolist())),
        "label_counts": {str(c): int((y == c).sum()) for c in (0, 1)},
        "components": comp_check,
        "calib": cal_checks,
    }

    side = {"p_temperature_max_abs_diff": vp.max_abs_diff(p, ap["p_temperature"])}

    analyses = {}
    for unit_name, units in (("component", unit_component), ("image", unit_image)):
        log(f"unit = {unit_name}: main analysis")
        main_res = evaluate(calC, p, y, pred, units, args.n_boot, args.seed)
        sets_main = main_res.pop("_sets")
        if unit_name == "component":
            side["sets_main_analysis"] = {
                v: side_by_side_sets(ap["sets_raw"][v], sets_main[v]) for v in VARIANTS}

        log(f"unit = {unit_name}: local recalibration")
        split = split_halves(units, SPLIT_SEED)
        is_cal = split.pop("is_calib")
        ic = np.flatnonzero(is_cal)
        ie = np.flatnonzero(~is_cal)
        cal_local = {v: calibrate(v, p[ic], y[ic], pred[ic], alpha) for v in VARIANTS}
        units_arr = np.asarray(units, dtype=object)
        ev = evaluate(cal_local, p[ie], y[ie], pred[ie], units_arr[ie], args.n_boot, args.seed)
        ev.pop("_sets")
        split["n_units_shared_between_halves"] = len(set(units_arr[ic]) & set(units_arr[ie]))
        split["calib_half_strata_counts"] = {
            g: {"n": int((pred[ic] == g).sum()), "n_referable": int(((pred[ic] == g) & (y[ic] == 1)).sum())}
            for g in PRED_STRATA}
        if ap["half"] is not None:
            split["side_by_side_half"] = side_by_side_half(ap["half"], is_cal)
        analyses[unit_name] = {
            "main_calib_C": main_res,
            "local_recalibration": {"split": split, "thresholds": cal_local, "evaluation": ev},
        }

    rej = analyses["component"]["main_calib_C"]["strata"]["Reject"]
    hi = rej["bootstrap"]["diff_x_class_minus_stratum"]["hi"]
    h4 = {
        "stratum": "Reject (predicted)",
        "n_referable": rej["n_referable"],
        "confirmatory_eligible": rej["n_referable"] >= MIN_REFERABLE_CONFIRMATORY,
        "min_referable_for_confirmatory": MIN_REFERABLE_CONFIRMATORY,
        "estimate_diff_x_class_minus_stratum": rej["diff_x_class_minus_stratum"],
        "ci95_lo": rej["bootstrap"]["diff_x_class_minus_stratum"]["lo"],
        "ci95_hi": hi,
        "criterion": "upper limit < 0",
        "criterion_met": bool(np.isfinite(hi) and hi < 0),
        "unit": "duplicate component",
        "bootstrap_seed": args.seed,
        "note": "computed with this verifier's seed, not the preregistered 20261112",
    }

    return {
        "meta": {
            "script": "scripts/verify_h4.py", "aptos": str(args.aptos), "calib_dir": str(calib_dir),
            "components": str(args.components), "alpha": alpha, "n_boot": args.n_boot,
            "bootstrap_seed": args.seed, "split_seed": SPLIT_SEED, "min_cell": MIN_CELL,
            "numpy_version": np.__version__, "python_version": sys.version.split()[0],
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 1),
            "json_conventions": "NaN -> null; +inf -> \"inf\"",
            "missed_definition": "referable image whose set is exactly {0}",
        },
        "input_checks": input_checks,
        "temperature": fit,
        "calib_C_thresholds": calC,
        "side_by_side": side,
        "h4_criterion": h4,
        "analyses": analyses,
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Independent verification of H4 (APTOS 2019).")
    ap.add_argument("--aptos", required=True, type=Path, help="c__aptos2019.csv")
    ap.add_argument("--calib-dir", required=True, type=Path, help="dir with c__calib_T.csv and c__calib_C.csv")
    ap.add_argument("--components", required=True, type=Path, help="aptos_components.csv (image,component)")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--alpha", type=float, default=0.10)
    args = ap.parse_args(argv)
    if args.n_boot < 1:
        ap.error("--n-boot must be >= 1")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    res = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(vp.sanitize(res), fh, indent=2, allow_nan=False)
    log(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
