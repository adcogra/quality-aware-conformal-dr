"""H4 on APTOS 2019 (preregistration/analysis_plan_P1.md, section 7).

H4 was pre-registered after the internal test set was opened and before APTOS was obtained.
This module uses the conformal functions of the frozen evaluation (`retdx.eval.conformal`)
unchanged.

- Confirmatory: in the predicted Reject stratum, the rate of missed referables (referable
  images whose set is exactly {not referable}) is lower with Mondrian stratum x class than with
  Mondrian by stratum, both with the calib_C thresholds of the opened test run (LAC, alpha 0.10,
  temperature). Paired difference (stratum x class - stratum) on the same images; 95 % percentile
  interval with 2,000 resamples, seed 20261112. Met if the upper limit is < 0. Not evaluated as
  confirmatory when the stratum has fewer than 30 referables.
- Resamples (amendment registered before APTOS was opened) are drawn by APTOS duplicate
  component (scripts/audit_duplicates_aptos.py) within the analysed stratum: all its images, so
  that the number of referables varies as in the power analysis (scripts/power_h4.py). The
  halves of the local recalibration keep components together. The same analysis by single
  image is a sensitivity analysis.
- Secondary, descriptive: the same in predicted Usable; coverage, mean set size and share of
  full sets; counts; and the local recalibration on two random halves of APTOS.
"""

from __future__ import annotations

import numpy as np

from retdx.eval.bootstrap import interval, make_resamples
from retdx.eval.conformal import (calibrate, calibrate_class_conditional, coverage_report, predict_sets,
                                  predict_sets_class_conditional)

ALPHA = 0.10
SEED = 20261112
MIN_REFERABLE = 30
STRATA = ("Good", "Usable", "Reject")
VARIANTS = ("mondrian_pred", "mondrian_pred_x_class")


def thresholds_from_json(thresholds: dict) -> dict:
    """Thresholds of the opened test run (thresholds.json, regime c, LAC) as the conformal functions take them."""
    by_stratum = {str(k): float(v) for k, v in thresholds["c|lac|mondrian_pred"].items()}
    by_cell = {}
    for key, value in thresholds["c|lac|mondrian_pred_x_class"].items():
        stratum, label = key.split("|")
        by_cell[(stratum, int(label))] = float(value)
    return {"mondrian_pred": by_stratum, "mondrian_pred_x_class": by_cell}


def prediction_sets(p, strata, thresholds: dict) -> dict:
    """LAC sets of the two variants (LAC is deterministic: the seed plays no role)."""
    return {"mondrian_pred": predict_sets("lac", p, thresholds["mondrian_pred"], strata),
            "mondrian_pred_x_class": predict_sets_class_conditional("lac", p, thresholds["mondrian_pred_x_class"], strata)}


def missed(sets: np.ndarray) -> np.ndarray:
    """Per image: the set is exactly {not referable}."""
    return sets[:, 0] & ~sets[:, 1]


def paired_difference(sets: dict, y, strata, stratum: str, n_boot: int, seed: int, clusters=None) -> dict:
    """Missed-referable rates of the two variants in one stratum, their paired difference and its interval.

    Resamples draw the clusters of the stratum's images (every image its own cluster if None).
    """
    y = np.asarray(y, dtype=int)
    in_stratum = np.flatnonzero(np.asarray(strata, dtype=object) == stratum)
    miss_s, miss_x = missed(sets["mondrian_pred"]), missed(sets["mondrian_pred_x_class"])
    positives = in_stratum[y[in_stratum] == 1]
    out = {"stratum": stratum, "n_images": int(len(in_stratum)), "n_referable": int(len(positives)),
           "missed_mondrian_pred": float(miss_s[positives].mean()) if len(positives) else float("nan"),
           "missed_mondrian_pred_x_class": float(miss_x[positives].mean()) if len(positives) else float("nan"),
           "both_miss": int((miss_s[positives] & miss_x[positives]).sum()),
           "only_mondrian_pred_misses": int((miss_s[positives] & ~miss_x[positives]).sum()),
           "only_x_class_misses": int((~miss_s[positives] & miss_x[positives]).sum())}
    out["difference"] = out["missed_mondrian_pred_x_class"] - out["missed_mondrian_pred"]
    ids = in_stratum if clusters is None else np.asarray(clusters, dtype=object)[in_stratum]
    out["n_clusters"] = int(len(set(ids.tolist())))
    if len(in_stratum) == 0:
        out.update(low=float("nan"), high=float("nan"))
        return out
    diffs = []
    for index in make_resamples(ids, n_boot, seed):
        chosen = in_stratum[index]
        pos = chosen[y[chosen] == 1]
        diffs.append(float(miss_x[pos].mean() - miss_s[pos].mean()) if len(pos) else float("nan"))
    out["low"], out["high"] = interval(np.array(diffs))
    return out


def describe_sets(sets: dict, y, strata, n_boot: int, seed: int, clusters=None) -> list[dict]:
    """Coverage (with a resampled interval), mean size and share of full sets, overall and by predicted stratum."""
    y = np.asarray(y, dtype=int)
    strata = np.asarray(strata, dtype=object)
    rows = []
    resamples = make_resamples(np.arange(len(y)) if clusters is None else np.asarray(clusters, dtype=object), n_boot, seed)
    for variant, used in sets.items():
        covered = used[np.arange(len(y)), y]
        report = coverage_report(used, y, strata)
        for subset, values in report.items():
            if subset == "all":
                mask = np.ones(len(y), dtype=bool)
            elif subset in ("class_0", "class_1"):
                mask = y == int(subset[-1])
            else:
                parts = subset.split("_")
                mask = strata == parts[1]
                if len(parts) == 4:
                    mask = mask & (y == int(parts[3]))
            samples = [float(covered[i][mask[i]].mean()) if mask[i].any() else float("nan") for i in resamples]
            low, high = interval(np.array(samples))
            rows.append({"variant": variant, "subset": subset, **values, "coverage_low": low, "coverage_high": high})
    return rows


def counts(y, strata) -> list[dict]:
    """Images and referables of APTOS in each predicted stratum and each (stratum, class) cell."""
    y = np.asarray(y, dtype=int)
    strata = np.asarray(strata, dtype=object)
    return [{"stratum": s, "n_images": int((strata == s).sum()), "n_referable": int(((strata == s) & (y == 1)).sum()),
             "n_class_0": int(((strata == s) & (y == 0)).sum())} for s in STRATA]


def split_halves(names, seed: int = SEED, clusters=None) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the calibration and evaluation halves.

    The clusters (duplicate components; every image its own cluster if None), sorted by name,
    are permuted with numpy.random.default_rng(seed); in that order, clusters go to the
    calibration half while the running number of images is at most floor(n / 2), and the rest
    to the evaluation half. With single images this is the permutation of the images sorted by
    name whose first half (rounded down) calibrates.
    """
    names = np.asarray(names, dtype=object)
    clusters = names if clusters is None else np.asarray(clusters, dtype=object)
    labels = np.array(sorted(set(clusters.tolist())), dtype=object)
    permuted = labels[np.random.default_rng(seed).permutation(len(labels))]
    unique, sizes = np.unique(clusters.astype(str), return_counts=True)
    size = dict(zip(unique.tolist(), sizes.tolist(), strict=True))
    running = np.cumsum([size[str(c)] for c in permuted])
    calib_clusters = set(permuted[running <= len(names) // 2].tolist())
    in_calib = np.array([c in calib_clusters for c in clusters], dtype=bool)
    order = np.argsort(names, kind="stable")
    return order[in_calib[order]], order[~in_calib[order]]


def local_recalibration(p, y, strata, names, n_boot: int, seed: int = SEED, clusters=None) -> dict:
    """Secondary: both variants recalibrated on one half of APTOS and evaluated on the other half."""
    p, y, strata = np.asarray(p, dtype=float), np.asarray(y, dtype=int), np.asarray(strata, dtype=object)
    names = np.asarray(names, dtype=object)
    clusters = names if clusters is None else np.asarray(clusters, dtype=object)
    calib, evaluation = split_halves(names, seed, clusters)
    thresholds = {"mondrian_pred": calibrate("lac", p[calib], y[calib], ALPHA, strata[calib]),
                  "mondrian_pred_x_class": calibrate_class_conditional("lac", p[calib], y[calib], ALPHA, strata[calib])}
    sets = prediction_sets(p[evaluation], strata[evaluation], thresholds)
    clusters_eval = clusters[evaluation]
    return {
        "n_calibration": int(len(calib)), "n_evaluation": int(len(evaluation)),
        "calibration_cells": [{"stratum": s, "class": c, "n": int(((strata[calib] == s) & (y[calib] == c)).sum()),
                               "threshold_x_class": thresholds["mondrian_pred_x_class"].get((s, c), float("inf"))}
                              for s in STRATA for c in (0, 1)],
        "calibration_strata": [{"stratum": s, "n": int((strata[calib] == s).sum()),
                                "threshold": thresholds["mondrian_pred"].get(s, float("inf"))} for s in STRATA],
        "paired": [paired_difference(sets, y[evaluation], strata[evaluation], s, n_boot, seed, clusters_eval)
                   for s in ("Reject", "Usable")],
        "sets": describe_sets(sets, y[evaluation], strata[evaluation], n_boot, seed, clusters_eval),
        "evaluation_image_names": names[evaluation].tolist(),
    }


def h4_analysis(p, y, strata, names, thresholds: dict, n_boot: int = 2000, seed: int = SEED, clusters=None) -> dict:
    """The whole pre-registered H4 analysis on given probabilities, labels and predicted strata.

    `clusters` are the APTOS duplicate components: the resampling unit, and what the halves keep
    together. The sensitivity block repeats the paired differences and the local recalibration by
    single image.
    """
    names = np.asarray(names, dtype=object)
    clusters = names if clusters is None else np.asarray(clusters, dtype=object)
    sets = prediction_sets(p, strata, thresholds)
    reject = paired_difference(sets, y, strata, "Reject", n_boot, seed, clusters)
    confirmatory = reject["n_referable"] >= MIN_REFERABLE
    decision = {
        "evaluated_as_confirmatory": bool(confirmatory),
        "n_referable_reject": reject["n_referable"],
        "criterion": "upper limit of the paired difference (x_class - stratum) < 0, resampling duplicate components",
        "met": bool(confirmatory and reject["high"] < 0),
        "note": None if confirmatory else f"fewer than {MIN_REFERABLE} referables in predicted Reject: descriptive only",
    }
    by_image_local = local_recalibration(p, y, strata, names, n_boot, seed, names)
    by_image_local.pop("evaluation_image_names")
    return {
        "decision": decision,
        "primary_reject": reject,
        "secondary_usable": paired_difference(sets, y, strata, "Usable", n_boot, seed, clusters),
        "sets": describe_sets(sets, y, strata, n_boot, seed, clusters),
        "counts": counts(y, strata),
        "n_clusters": int(len(set(clusters.tolist()))),
        "local_recalibration": local_recalibration(p, y, strata, names, n_boot, seed, clusters),
        "sensitivity_by_image": {
            "primary_reject": paired_difference(sets, y, strata, "Reject", n_boot, seed, names),
            "secondary_usable": paired_difference(sets, y, strata, "Usable", n_boot, seed, names),
            "local_recalibration": by_image_local,
        },
        "_sets": sets,
    }
