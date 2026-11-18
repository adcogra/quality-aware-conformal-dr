#!/usr/bin/env python
"""Block B: exploratory analyses added after the test set was opened (supplementary material).

No training and no new inference: every analysis re-reads the saved per-image predictions
(member logits, temperature, quality-head stratum), the calib_C thresholds of the test run and
the partitions. The output goes to OUTPUT_ROOT/phase4_extra/<commit8>/. Each table carries
analysis_status and the MLflow run the tag analysis_status=exploratory_post_test.

Default configuration: 5-member ensemble of regime (c) of the core, LAC, alpha = 0.10, with
temperature. Bootstrap: 2,000 resamples, seed 20261117, by patient cluster (EyePACS, Messidor-2)
or by duplicate component (APTOS). B5 re-uses the study seed (20261111) so that the version with
temperature reproduces the frozen tables exactly before the version without it is computed.

    python scripts/block_b.py --output-root OUTPUTS --test-dir OUTPUTS/eval_phase4/test_<commit8> \
        --seed-dir s2=DIR --seed-dir s3=DIR --h4-dir OUTPUTS/eval_h4/aptos2019_<commit8> \
        --data-root DATA [--only B1,B2,...] [--n-boot 2000]

Other inputs default to the layout of OUTPUT_ROOT and DATA written by the pipeline:
OUTPUTS/audit/duplicates_aptos_v3/aptos_components.csv, OUTPUTS/audit/duplicates_v3/candidate_pairs_v2.csv,
OUTPUTS/splits/eyepacs_manifest.csv, OUTPUTS/preprocessed/eyepacs_512/records.csv,
DATA/messidor2/messidor-2.csv and DATA/messidor2/krause_grades/messidor_data.csv.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from retdx.eval.bootstrap import fixed_sequence, holm_intervals, interval, make_resamples
from retdx.eval.conformal import calibrate, calibrate_class_conditional, predict_sets, predict_sets_class_conditional
from retdx.eval.uncertainty import decompose
from retdx.metrics.classification import roc_auc

_spec = importlib.util.spec_from_file_location("block_b_lib", Path(__file__).resolve().parent / "block_b_lib.py")
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)

STATUS = "added after test opening; exploratory"
SEED, STUDY_SEED, ALPHA = 20261117, 20261111, 0.10
STRATA = ("Good", "Usable", "Reject")
LEVELS = ("none", "mild", "moderate", "severe")
FALLBACK = ("fallback_bbox", "fallback_full")


# ----------------------------------------------------------------------------------------------- data
def read_predictions(path: Path, **kwargs) -> pd.DataFrame:
    """Per-image predictions, with every set column re-read as text (dtype=str, keep_default_na=False).

    Read as numbers, the full set "01" would become 1 and the empty set "" NaN. parse_sets
    then accepts only the encode_sets vocabulary and stops on anything else.
    """
    df = pd.read_csv(path, **kwargs)
    cols = [c for c in df.columns if c.startswith("set_")]
    if cols:
        df[cols] = pd.read_csv(path, usecols=cols, dtype=str, keep_default_na=False)[cols]
        for c in cols:
            lib.parse_sets(df[c].tolist())  # vocabulary check at load time
    return df


class Data:
    def __init__(self, root: Path, data_root: Path, test_dir: Path, seed_dirs: dict[str, Path], h4_dir: Path):
        self.p4 = test_dir
        self.extA = seed_dirs
        self.root, self.data_root = root, data_root
        frozen = json.loads((self.p4 / "thresholds.json").read_text())
        self.th = frozen["thresholds"]
        # thresholds.json "temperature" is only a flag (True); the fitted values are in summary.json.
        self.temperature = {k: float(v) for k, v in json.loads((self.p4 / "summary.json").read_text())["temperatures"].items()}
        pred = self.p4 / "predictions"
        self.test = read_predictions(pred / "c__test.csv", dtype={"eyeq": object, "predicted_stratum": object})
        self.calib = read_predictions(pred / "c__calib_C.csv", dtype={"eyeq": object, "predicted_stratum": object})
        self.messidor = read_predictions(pred / "c__messidor2.csv", dtype={"eyeq": object, "predicted_stratum": object})
        aptos = read_predictions(h4_dir / "predictions" / "c__aptos2019.csv",
                            dtype={"predicted_stratum": object, "image": str})
        comp = pd.read_csv(root / "audit" / "duplicates_aptos_v3" / "aptos_components.csv", dtype=str)
        aptos = aptos.merge(comp, on="image", how="left", validate="one_to_one")
        assert aptos["component"].notna().all(), "APTOS image without component"
        aptos["cluster"] = "x" + aptos["component"]
        self.aptos = aptos
        manifest = pd.read_csv(root / "splits" / "eyepacs_manifest.csv", dtype={"patient": str})
        self.manifest = manifest.set_index("image")
        self.test["patient"] = self.manifest.loc[self.test["image"], "patient"].to_numpy()
        # Messidor-2 patients: the two images of each exam in messidor-2.csv. A missing image stops the run.
        pairs = pd.read_csv(data_root / "messidor2" / "messidor-2.csv", sep=";")
        exam, patient_edges = {}, []
        for k, row in pairs.iterrows():
            stems = [Path(str(row[col]).strip()).stem for col in pairs.columns]
            for s in stems:
                exam[s] = f"exam{k}"
            patient_edges.append(tuple(stems))
        missing = [i for i in self.messidor["image"] if i not in exam]
        if missing:
            raise SystemExit(f"messidor2: {len(missing)} images without an exam in messidor-2.csv, e.g. {missing[:3]}")
        self.messidor["patient"] = [exam[i] for i in self.messidor["image"]]
        # Bootstrap unit of Messidor-2: connected component of "same patient" and
        # "v3 duplicate" (frozen duplicate_pairs, 14 cells and 20 inliers), so no patient is split.
        from retdx.data.external import duplicate_pairs, load_candidate_pairs
        candidates = load_candidate_pairs(root / "audit" / "duplicates_v3" / "candidate_pairs_v2.csv")
        dup_edges = duplicate_pairs(candidates, "messidor2", 14, 20)
        self.messidor["cluster_saved"] = self.messidor["cluster"]
        self.messidor["cluster"] = "m" + pd.Series(lib.connected_clusters(self.messidor["image"], patient_edges + dup_edges)).astype(str)
        per_cluster = self.messidor.groupby("cluster")["patient"].nunique()
        same_partition = (self.messidor.groupby("cluster")["cluster_saved"].nunique().max() == 1
                          and self.messidor.groupby("cluster_saved")["cluster"].nunique().max() == 1)
        self.messidor_clusters = {"n_images": len(self.messidor), "n_patients": int(self.messidor["patient"].nunique()),
                                  "n_duplicate_pairs_v3": len(dup_edges), "n_clusters": int(len(per_cluster)),
                                  "n_clusters_joining_more_than_one_patient": int((per_cluster > 1).sum()),
                                  "same_partition_as_saved_cluster_column": bool(same_partition)}
        # The patient bootstrap weight is that of the patient's cluster: every patient must sit in one cluster.
        for name, df in (("eyepacs_test", self.test), ("messidor2", self.messidor)):
            spread = int((df.groupby("patient")["cluster"].nunique() > 1).sum())
            if spread:
                raise SystemExit(f"{name}: {spread} patients span more than one cluster")
        for df in (self.test, self.calib, self.messidor, self.aptos):
            df["eyeq"] = df["eyeq"].where(df["eyeq"].isin(STRATA), None) if "eyeq" in df else None

    def thresholds(self, method: str, grouping: str, regime: str = "c", source: dict | None = None) -> dict:
        th = (source or self.th)[f"{regime}|{method}|{grouping}"]
        if grouping.endswith("_x_class"):
            return {(k.split("|")[0], int(k.split("|")[1])): float(v) for k, v in th.items()}
        return {k: float(v) for k, v in th.items()}


def sets_for(d: Data, df: pd.DataFrame, strategy: str, method: str = "lac") -> np.ndarray:
    """Sets of one strategy with the frozen calib_C thresholds (LAC) or the saved columns (APS)."""
    if method == "aps":
        base = {"defer_reject_pred": "mondrian_pred", "eyeq_x_class": "mondrian_eyeq_x_class",
                "pred_x_class": "mondrian_pred_x_class"}.get(strategy, strategy)
        sets = lib.parse_sets(df[f"set_aps_{base}"].tolist())
    else:
        p = df["p_temperature"].to_numpy()
        eyeq, pred = df["eyeq"].to_numpy(dtype=object), df["predicted_stratum"].to_numpy(dtype=object)
        if strategy == "marginal":
            sets = predict_sets("lac", p, d.thresholds("lac", "marginal"))
        elif strategy == "mondrian_eyeq":
            sets = predict_sets("lac", p, d.thresholds("lac", "mondrian_eyeq"), eyeq)
        elif strategy in ("mondrian_pred", "defer_reject_pred"):
            sets = predict_sets("lac", p, d.thresholds("lac", "mondrian_pred"), pred)
        elif strategy == "eyeq_x_class":
            sets = predict_sets_class_conditional("lac", p, d.thresholds("lac", "mondrian_eyeq_x_class"), eyeq)
        elif strategy == "pred_x_class":
            sets = predict_sets_class_conditional("lac", p, d.thresholds("lac", "mondrian_pred_x_class"), pred)
        else:
            raise ValueError(strategy)
    if strategy == "defer_reject_pred":
        sets = sets.copy()
        sets[df["predicted_stratum"].to_numpy(dtype=object) == "Reject"] = True
    return sets


def subsets(df: pd.DataFrame, with_eyeq: bool) -> dict[str, np.ndarray]:
    out = {"all": np.ones(len(df), dtype=bool)}
    if with_eyeq:
        e = df["eyeq"].to_numpy(dtype=object)
        out["all_with_eyeq"] = np.isin(e, STRATA)
        out.update({f"eyeq_{s}": e == s for s in STRATA})
    p = df["predicted_stratum"].to_numpy(dtype=object)
    out.update({f"pred_{s}": p == s for s in STRATA})
    return out


def rate_rows(indicators, masks, weights, extra) -> list[dict]:
    rows = []
    for subset, mask in masks.items():
        point = lib.weighted_rates(indicators, mask)
        boot = lib.weighted_rates(indicators, mask, weights)
        n = int(mask.sum())
        for metric, value in point.items():
            num, den = indicators[metric]
            low, high = lib.percentile_interval(boot[metric])
            rows.append({**extra, "subset": subset, "n": n, "metric": metric, "denominator_n": int((np.asarray(den) & mask).sum()),
                         "numerator_n": int((np.asarray(num, dtype=float) * mask).sum()) if metric != "mean_size" else "",
                         "value": value, "low": low, "high": high})
    return rows


def write(out: Path, name: str, rows) -> Path:
    df = pd.DataFrame(rows)
    df.insert(0, "analysis_status", STATUS)
    path = out / name
    df.to_csv(path, index=False)
    return path


def figure(path: Path, draw) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    draw(ax)
    ax.tick_params(labelsize=7)
    fig.text(0.99, 0.005, "draft; exploratory, after test opening", ha="right", va="bottom", fontsize=5, color="0.4")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------------------------------- analyses
def datasets(d: Data):
    return {"eyepacs_test": (d.test, True, True), "messidor2": (d.messidor, False, True), "aptos2019": (d.aptos, False, False)}


def b1(d: Data, out: Path, n_boot: int, log: dict) -> None:
    rows, prow, checks = [], [], []
    for name, (df, with_eyeq, with_patient) in datasets(d).items():
        y = df["label"].to_numpy().astype(int)
        w = lib.cluster_weights(df["cluster"], n_boot, SEED)
        masks = subsets(df, with_eyeq)
        strategies = ["marginal", "mondrian_pred", "pred_x_class", "defer_reject_pred"]
        if with_eyeq:
            strategies[1:1] = ["mondrian_eyeq", "eyeq_x_class"]
        methods = ["lac", "aps"] if name == "eyepacs_test" else ["lac"]
        for method in methods:
            for strategy in strategies:
                sets = sets_for(d, df, strategy, method)
                if method == "lac" and strategy != "defer_reject_pred":
                    col = {"marginal": "marginal", "mondrian_eyeq": "mondrian_eyeq", "mondrian_pred": "mondrian_pred",
                           "eyeq_x_class": "mondrian_eyeq_x_class", "pred_x_class": "mondrian_pred_x_class"}[strategy]
                    if f"set_lac_{col}" in df:
                        saved = lib.parse_sets(df[f"set_lac_{col}"].tolist())
                        checks.append({"dataset": name, "strategy": strategy, "sets_differing_from_saved": int((saved != sets).any(axis=1).sum())})
                extra = {"dataset": name, "method": method, "strategy": strategy}
                rows += rate_rows(lib.operational_indicators(sets, y), masks, w, extra)
                if with_patient:
                    dec = lib.patient_decisions(sets, y, df["patient"].to_numpy(dtype=object))
                    first = np.unique(dec["image_patient"], return_index=True)[1]
                    pw = w[:, first]
                    for r in rate_rows(lib.patient_indicators(dec), {"all_patients": np.ones(len(first), bool)}, pw, extra):
                        prow.append(r)
    write(out, "B1_checks_sets_vs_saved.csv", checks)
    bad = [c for c in checks if c["sets_differing_from_saved"]]
    if len(checks) != 10:  # EyePACS 5, Messidor-2 3, APTOS 2 saved LAC columns
        raise SystemExit(f"STOP: expected 10 LAC set comparisons, got {len(checks)}: {checks}")
    if bad:  # recomputed LAC sets must equal the saved ones exactly
        raise SystemExit(f"STOP: recomputed LAC sets differ from the saved ones: {bad}")
    write(out, "B1_operational.csv", rows)
    write(out, "B1_operational_patient.csv", prow)
    log["B1"] = {"rows": len(rows), "patient_rows": len(prow), "lac_sets_checked": checks, "messidor2_clusters": d.messidor_clusters}


def b2(d: Data, out: Path, n_boot: int, log: dict) -> None:
    rows, cells = [], []
    for name, (df, with_eyeq, _) in datasets(d).items():
        y = df["label"].to_numpy().astype(int)
        w = lib.cluster_weights(df["cluster"], n_boot, SEED)
        for grouping in (["pred", "eyeq"] if with_eyeq else ["pred"]):
            col = "predicted_stratum" if grouping == "pred" else "eyeq"
            keep = d.calib[col].isin(STRATA).to_numpy()
            pc, yc, gc = d.calib["p_temperature"].to_numpy()[keep], d.calib["label"].to_numpy()[keep], d.calib[col].to_numpy(dtype=object)[keep]
            ge = df[col].to_numpy(dtype=object)
            masks = subsets(df, grouping == "eyeq" or with_eyeq)
            for a1 in (0.05, 0.10):
                for a0 in (0.05, 0.10, 0.15, 0.20):
                    t = lib.asymmetric_class_thresholds(pc, yc, gc, a1, a0)
                    if name == "eyepacs_test":
                        for (g, c), v in t.items():
                            n_cell = int(((gc == g) & (yc == c)).sum())
                            cells.append({"grouping": grouping, "alpha_1": a1, "alpha_0": a0, "stratum": g, "class": c, "n_calib": n_cell,
                                          "min_n_needed": lib.min_cell_size(a1 if c == 1 else a0), "threshold": v, "infinite": bool(np.isinf(v))})
                    sets = predict_sets_class_conditional("lac", df["p_temperature"].to_numpy(), t, ge)
                    ind = lib.operational_indicators(sets, y)
                    ind = {k: ind[k] for k in ("coverage_referable", "coverage_non_referable", "missed_referable", "mean_size", "deferred")}
                    rows += rate_rows(ind, masks, w, {"dataset": name, "grouping": grouping, "alpha_1": a1, "alpha_0": a0})
    write(out, "B2_asymmetric_alpha.csv", rows)
    write(out, "B2_calibration_cells.csv", cells)
    df = pd.DataFrame(rows)
    sel = df[(df.dataset == "eyepacs_test")]

    def draw(ax):
        for grouping, marker, reject in (("pred", "o", "pred_Reject"), ("eyeq", "s", "eyeq_Reject")):
            s = sel[sel.grouping == grouping]
            x = s[(s.subset == "all") & (s.metric == "deferred")].set_index(["alpha_1", "alpha_0"])["value"]
            yv = s[(s.subset == reject) & (s.metric == "missed_referable")].set_index(["alpha_1", "alpha_0"])["value"]
            ax.plot(100 * x.values, 100 * yv.loc[x.index].values, marker, ms=3, label=f"stratum x class ({grouping}), {reject.split('_')[0]} Reject")
            for (a1, a0), xv in x.items():
                ax.annotate(f"{a1:g}/{a0:g}", (100 * xv, 100 * yv.loc[(a1, a0)]), fontsize=4)
        ax.set_xlabel("Deferred to grader, all images (%)", fontsize=7)
        ax.set_ylabel("Missed referable in Reject (%)", fontsize=7)
        ax.legend(fontsize=5)
    figure(out / "B2_frontier_eyepacs_test.pdf", draw)
    log["B2"] = {"rows": len(rows), "infinite_cells_eyepacs": int(sum(c["infinite"] for c in cells))}


def b3(d: Data, out: Path, reps: int, log: dict) -> None:
    rng = np.random.default_rng(SEED)
    pc, yc = d.calib["p_temperature"].to_numpy(), d.calib["label"].to_numpy().astype(int)
    gc = d.calib["predicted_stratum"].to_numpy(dtype=object)
    pt, yt = d.test["p_temperature"].to_numpy(), d.test["label"].to_numpy().astype(int)
    gt = d.test["predicted_stratum"].to_numpy(dtype=object)
    reject = gt == "Reject"
    rows, summary = [], []

    def metrics(sets, yy, rej):
        ind = lib.operational_indicators(sets, yy)
        out = {}
        for sub, m in (("all", np.ones(len(yy), bool)), ("pred_Reject", rej)):
            r = lib.weighted_rates({k: ind[k] for k in ("coverage_referable", "coverage_non_referable", "missed_referable")}, m)
            out.update({f"{k}_{sub}": v for k, v in r.items()})
        return out

    for prev in (0.10, 0.20, 0.40, 0.60):
        for rep in range(reps):
            idx = np.concatenate([np.flatnonzero(gc == s)[lib.resample_to_prevalence(yc[gc == s], prev, rng)] for s in STRATA])
            for method in ("mondrian_pred", "pred_x_class"):
                if method == "mondrian_pred":
                    t = calibrate("lac", pc[idx], yc[idx], ALPHA, gc[idx])
                    sets = predict_sets("lac", pt, t, gt)
                else:
                    t = calibrate_class_conditional("lac", pc[idx], yc[idx], ALPHA, gc[idx])
                    sets = predict_sets_class_conditional("lac", pt, t, gt)
                rows.append({"part": "recalibrated_on_calib_C_at_prevalence", "prevalence": prev, "rep": rep, "method": method,
                             "n_infinite": int(sum(np.isinf(v) for v in t.values())), **metrics(sets, yt, reject)})
            # Control: original thresholds, test resampled to the same prevalence within each predicted stratum.
            tidx = np.concatenate([np.flatnonzero(gt == s)[lib.resample_to_prevalence(yt[gt == s], prev, rng)] for s in STRATA])
            for method, fn in (("mondrian_pred", lambda p, g: predict_sets("lac", p, d.thresholds("lac", "mondrian_pred"), g)),
                               ("pred_x_class", lambda p, g: predict_sets_class_conditional("lac", p, d.thresholds("lac", "mondrian_pred_x_class"), g))):
                sets = fn(pt[tidx], gt[tidx])
                rows.append({"part": "control_test_resampled_original_thresholds", "prevalence": prev, "rep": rep, "method": method,
                             **metrics(sets, yt[tidx], gt[tidx] == "Reject")})
    df = pd.DataFrame(rows)
    write(out, "B3_prevalence_reps.csv", rows)
    value_cols = [c for c in df.columns if c.startswith(("coverage", "missed"))]
    for (part, prev, method), g in df.groupby(["part", "prevalence", "method"]):
        for c in value_cols:
            v = g[c].to_numpy(dtype=float)
            summary.append({"part": part, "prevalence": prev, "method": method, "quantity": c, "mean": float(np.nanmean(v)),
                            "p2_5": float(np.nanquantile(v, 0.025)), "p97_5": float(np.nanquantile(v, 0.975)), "reps": len(v)})
    write(out, "B3_prevalence_summary.csv", summary)
    s = pd.DataFrame(summary)

    def draw(ax):
        part = s[s.part == "recalibrated_on_calib_C_at_prevalence"]
        for method, ls in (("mondrian_pred", "-"), ("pred_x_class", "--")):
            for q, color in (("coverage_referable_all", "C3"), ("coverage_non_referable_all", "C0")):
                g = part[(part.method == method) & (part.quantity == q)].sort_values("prevalence")
                ax.plot(100 * g.prevalence, g["mean"], ls, color=color, lw=1, label=f"{method}, {q.split('_all')[0].replace('coverage_', '')}")
                ax.fill_between(100 * g.prevalence, g.p2_5, g.p97_5, color=color, alpha=0.15)
        ax.axhline(0.9, color="0.5", lw=0.5)
        ax.set_xlabel("Referable prevalence in calib_C strata (%)", fontsize=7)
        ax.set_ylabel("Coverage on EyePACS test", fontsize=7)
        ax.legend(fontsize=5)
    figure(out / "B3_coverage_vs_calibration_prevalence.pdf", draw)
    log["B3"] = {"reps": reps}


def b4(d: Data, out: Path, reps: int, log: dict) -> None:
    rows, summary = [], []
    # Units: APTOS duplicate components; Messidor-2 patient-and-duplicate clusters (whole patients).
    # One generator per (dataset, n_cal), so that adding a calibration size does not
    # change the other draws; set size and full sets are reported.
    for k_ds, (name, df, unit) in enumerate((("aptos2019", d.aptos, "cluster"), ("messidor2", d.messidor, "cluster"))):
        p, y = df["p_temperature"].to_numpy(), df["label"].to_numpy().astype(int)
        g = df["predicted_stratum"].to_numpy(dtype=object)
        units = df[unit].to_numpy(dtype=object)
        for n_cal in (50, 100, 200, 300, 500, 750, 1000):
            rng = np.random.default_rng([SEED, k_ds, n_cal])
            for rep in range(reps):
                cal = lib.units_split(units, n_cal, rng)
                ev = ~cal
                for method in ("marginal", "mondrian_pred", "pred_x_class"):
                    if method == "marginal":
                        t = calibrate("lac", p[cal], y[cal], ALPHA)
                        sets = predict_sets("lac", p[ev], t)
                        n_inf = int(np.isinf(t["__all__"]))
                    elif method == "mondrian_pred":
                        t = calibrate("lac", p[cal], y[cal], ALPHA, g[cal])
                        sets = predict_sets("lac", p[ev], t, g[ev])
                        n_inf = sum(np.isinf(t.get(s, np.inf)) for s in STRATA)
                    else:
                        t = calibrate_class_conditional("lac", p[cal], y[cal], ALPHA, g[cal])
                        sets = predict_sets_class_conditional("lac", p[ev], t, g[ev])
                        n_inf = sum(np.isinf(t.get((s, c), np.inf)) for s in STRATA for c in (0, 1))
                    r = lib.weighted_rates({k: v for k, v in lib.operational_indicators(sets, y[ev]).items()
                                            if k in ("coverage", "coverage_referable", "coverage_non_referable", "missed_referable", "deferred",
                                                     "mean_size", "frac_set_01")},
                                           np.ones(ev.sum(), bool))
                    rows.append({"dataset": name, "n_cal_target": n_cal, "n_cal": int(cal.sum()), "n_eval": int(ev.sum()), "rep": rep,
                                 "method": method, "n_infinite_cells": int(n_inf), **r})
    df = pd.DataFrame(rows)
    write(out, "B4_local_recalibration_reps.csv", rows)
    for (name, n_cal, method), gr in df.groupby(["dataset", "n_cal_target", "method"]):
        for c in ("coverage", "coverage_referable", "coverage_non_referable", "missed_referable", "deferred", "mean_size", "frac_set_01",
                  "n_infinite_cells", "n_cal"):
            v = gr[c].to_numpy(dtype=float)
            summary.append({"dataset": name, "n_cal_target": n_cal, "method": method, "quantity": c, "mean": float(np.nanmean(v)),
                            "p2_5": float(np.nanquantile(v, 0.025)), "p97_5": float(np.nanquantile(v, 0.975)), "reps": len(v)})
        summary.append({"dataset": name, "n_cal_target": n_cal, "method": method, "quantity": "frac_reps_coverage_ge_0.88",
                        "mean": float((gr["coverage"] >= 0.88).mean()), "p2_5": "", "p97_5": "", "reps": len(gr)})
        summary.append({"dataset": name, "n_cal_target": n_cal, "method": method, "quantity": "frac_reps_any_infinite_cell",
                        "mean": float((gr["n_infinite_cells"] > 0).mean()), "p2_5": "", "p97_5": "", "reps": len(gr)})
    write(out, "B4_local_recalibration_summary.csv", summary)
    s = pd.DataFrame(summary)
    for name in ("aptos2019", "messidor2"):
        def draw(ax, name=name):
            for method, color in (("marginal", "C7"), ("mondrian_pred", "C0"), ("pred_x_class", "C3")):
                g = s[(s.dataset == name) & (s.method == method) & (s.quantity == "coverage")].sort_values("n_cal_target")
                ax.plot(g.n_cal_target, g["mean"].astype(float), "-o", ms=2, color=color, lw=1, label=method)
                ax.fill_between(g.n_cal_target, g.p2_5.astype(float), g.p97_5.astype(float), color=color, alpha=0.15)
            ax.axhline(0.9, color="0.5", lw=0.5)
            ax.axhline(0.88, color="0.5", lw=0.5, ls=":")
            ax.set_xlabel(f"Local calibration images ({name})", fontsize=7)
            ax.set_ylabel("Coverage on the rest", fontsize=7)
            ax.legend(fontsize=5)
        figure(out / f"B4_coverage_vs_ncal_{name}.pdf", draw)
    log["B4"] = {"reps": reps}


def b5(d: Data, out: Path, n_boot: int, log: dict) -> None:
    # (a) AUC by regime and synthetic level on the Good test images (from the frozen table).
    auc = pd.read_csv(d.p4 / "auc_ci.csv")
    a = auc[auc["set"].str.startswith("test_good@")]  # frozen labels: test_good@none|mild|moderate|severe
    if len(a) != 12:
        raise SystemExit(f"B5a: expected 12 rows (3 regimes x 4 levels), found {len(a)}")
    write(out, "B5a_auc_by_synthetic_level.csv", a.assign(level=a["set"].str.replace("test_good@", "")).to_dict("records"))
    # (b) H3 with calib_C resampled, 9 ensembles (from the frozen sequences tables).
    rows_b, rows_c = [], []
    ens = {"core": d.p4, **d.extA}
    for e, path in ens.items():
        seq = pd.read_csv(path / "sequences.csv")
        s = seq[seq.family.str.startswith("H3 LAC, primary (calib_C resampled")]
        for _, r in s.iterrows():
            rows_b.append({"ensemble": e, "regime": r.family.split("regime ")[1][0], "step": r.contrast, "criterion": r.criterion,
                           "low_95": r.low_95, "high_95": r.high_95, "met": r.met, "accepted": r.accepted})
        # (c) missed referable in Reject with stratum x class, EyeQ (frozen table) and predicted (recomputed).
        cov = pd.read_csv(path / "coverage.csv")
        th = json.loads((path / "thresholds.json").read_text())["thresholds"]
        for regime in "abc":
            row = cov[(cov.regime == regime) & (cov["set"] == "test") & (cov.temperature) & (cov.alpha == 0.1) & (cov.method == "lac")
                      & (cov.grouping == "mondrian_eyeq_x_class") & (cov.subset == "group_Reject")]
            pred = pd.read_csv(path / "predictions" / f"{regime}__test.csv", dtype={"predicted_stratum": object})
            tt = {(k.split("|")[0], int(k.split("|")[1])): v for k, v in th[f"{regime}|lac|mondrian_pred_x_class"].items()}
            sets = predict_sets_class_conditional("lac", pred["p_temperature"].to_numpy(), tt, pred["predicted_stratum"].to_numpy(dtype=object))
            m = pred["predicted_stratum"].to_numpy(dtype=object) == "Reject"
            yy = pred["label"].to_numpy().astype(int)
            rows_c.append({"ensemble": e, "regime": regime, "eyeq_Reject_missed": float(row.missed_referable_rate.iloc[0]),
                           "pred_Reject_missed": float(((sets[:, 0] & ~sets[:, 1]) & (yy == 1) & m).sum() / ((yy == 1) & m).sum()),
                           "pred_Reject_referables": int(((yy == 1) & m).sum())})
    write(out, "B5b_h3_calibC_resampled_9_ensembles.csv", rows_b)
    write(out, "B5c_missed_reject_x_class_9_ensembles.csv", rows_c)
    # (d) Table II sequence without temperature next to the version with it (same code, study seed).
    rows_d, check, reproduced, diag = b5d(d, n_boot)
    write(out, "B5d_table2_with_without_temperature.csv", rows_d)
    write(out, "B5d_check_with_temperature_vs_frozen.csv", check)
    log["B5"] = {"b_rows": len(rows_b), "c_rows": len(rows_c), "d_checks": len(check), "d_diagnosis": diag,
                 "d_table2_reproduced_within_1e-6": reproduced, "d_without_temperature_computed": reproduced}
    # (c) The definition used in the manuscript (regime c, predicted stratum x class, missed
    # referable rate in EyeQ Reject, the 3 ensembles of c) and, apart, EyeQ x class by regime.
    rows_m, rows_e = [], []
    for e, path in ens.items():
        cov = pd.read_csv(path / "coverage.csv")
        sel = cov[(cov["set"] == "test") & (cov.temperature) & (cov.alpha == 0.1) & (cov.method == "lac") & (cov.subset == "group_Reject")]
        for regime in "abc":
            for grouping, target in (("mondrian_pred_x_class", rows_m), ("mondrian_eyeq_x_class", rows_e)):
                if grouping == "mondrian_pred_x_class" and regime != "c":
                    continue
                r = sel[(sel.regime == regime) & (sel.grouping == grouping)]
                assert len(r) == 1, (e, regime, grouping)
                target.append({"ensemble": e, "regime": regime, "variant": grouping, "subset": "EyeQ Reject",
                               "missed_referable_rate": float(r.missed_referable_rate.iloc[0]), "n_images": int(r.n.iloc[0])})
    write(out, "B5c_manuscript_definition_pred_x_class_eyeq_reject.csv", rows_m)
    write(out, "B5c_eyeq_x_class_eyeq_reject_by_regime.csv", rows_e)


def logit_precision(path: Path) -> dict:
    """Significant digits of the saved member logits and whether each one is the shortest text of a float32."""
    import csv as _csv
    digits, not_f32, n = 0, 0, 0
    with open(path, newline="") as f:
        for row in _csv.DictReader(f):
            for k in range(5):
                s = row[f"logit_member{k}"]
                mant = s.lstrip("-").split("e")[0].replace(".", "").lstrip("0")
                digits = max(digits, len(mant))
                not_f32 += str(np.float32(s)) != s
                n += 1
    return {"file": path.name, "values": n, "max_significant_digits": digits, "values_not_shortest_float32_text": int(not_f32)}


def table2(d: Data, n_boot: int, temperature: bool, float32_logits: bool) -> dict:
    """Table II families (H1; H3 of regime c conditional on calib_C; H2 of regime c) from the saved predictions,
    with or without the temperature, with the frozen functions and the study seed and resamples."""
    from retdx.eval.calibration import sigmoid
    pred = d.p4 / "predictions"
    tables = {r: pd.read_csv(pred / f"{r}__test.csv", dtype={"eyeq": object, "predicted_stratum": object}) for r in "abc"}
    calib = {r: pd.read_csv(pred / f"{r}__calib_C.csv", dtype={"eyeq": object, "predicted_stratum": object}) for r in "abc"}
    levels = {lv: pd.read_csv(pred / f"c__test_good_at_{lv}.csv") for lv in LEVELS}
    t = tables["a"]
    y = t["label"].to_numpy().astype(int)
    eyeq = t["eyeq"].where(t["eyeq"].isin(STRATA), None).to_numpy(dtype=object)
    resamples = make_resamples(t["cluster"].to_numpy(dtype=object), n_boot, STUDY_SEED)
    low_mask, good_mask = np.isin(eyeq, ["Usable", "Reject"]), eyeq == "Good"
    col = "p_temperature" if temperature else "p_raw"

    def aucs(r, mask):
        p = tables[r][col].to_numpy()
        return np.array([roc_auc(y[i][mask[i]], p[i][mask[i]]) for i in resamples])
    a_low, a_good = aucs("a", low_mask), aucs("a", good_mask)
    steps = []
    for other in ("b", "c"):
        steps.append((f"{other}-a Usable+Reject (gain)", aucs(other, low_mask) - a_low, "lower_gt", 0.0))
        steps.append((f"{other}-a Good (non-inferiority)", aucs(other, good_mask) - a_good, "lower_gt", -0.01))
    fams = {"H1 (fixed sequence)": fixed_sequence(steps)}
    pc, pe = calib["c"][col].to_numpy(), tables["c"][col].to_numpy()
    yc = calib["c"]["label"].to_numpy().astype(int)
    ec = calib["c"]["eyeq"].where(calib["c"]["eyeq"].isin(STRATA), None).to_numpy(dtype=object)
    gp_c, gp_e = calib["c"]["predicted_stratum"].to_numpy(dtype=object), tables["c"]["predicted_stratum"].to_numpy(dtype=object)
    reject = eyeq == "Reject"
    steps = []
    for name, gc, ge, kind, bound in (("H3a marginal", None, None, "upper_lt", 0.9), ("H3b mondrian_eyeq", ec, eyeq, "lower_ge", 0.87),
                                      ("H3c mondrian_pred", gp_c, gp_e, "lower_ge", 0.87)):
        keep = np.ones(len(pc), bool) if gc is None else np.array([g is not None for g in gc])
        th = calibrate("lac", pc[keep], yc[keep], ALPHA, None if gc is None else gc[keep], seed=STUDY_SEED)
        covered = predict_sets("lac", pe, th, ge, seed=STUDY_SEED + 1)[np.arange(len(y)), y]
        steps.append((name, np.array([covered[i[reject[i]]].mean() for i in resamples]), kind, bound))
    fams["H3 LAC (regime c, conditional on calib_C)"] = fixed_sequence(steps)
    T = d.temperature["c"]  # fitted on calib_T (summary.json); the thresholds.json field is only a flag

    def unc(df):
        logits = df[[f"logit_member{k}" for k in range(5)]].to_numpy(dtype=np.float32 if float32_logits else float).T
        # evaluate.py: float32 logits divided by T (float32 arithmetic), then the frozen sigmoid (float64)
        return decompose(sigmoid(logits / T if temperature else logits))
    u = unc(tables["c"])
    real = np.isin(eyeq, STRATA)
    order = np.array([{"Good": 0, "Usable": 1, "Reject": 2}.get(q, -1) for q in eyeq])

    def rho(values, index):
        k = index[real[index]]
        return spearmanr(values[k], order[k]).statistic
    h2 = {"real (EyeQ)": np.array([rho(u["epistemic"], i) for i in resamples]),
          "epistemic minus aleatoric (EyeQ)": np.array([rho(u["epistemic"], i) - rho(u["aleatoric"], i) for i in resamples])}
    values = np.concatenate([unc(levels[lv])["epistemic"] for lv in LEVELS])
    lvl = np.repeat(np.arange(4), len(levels["none"]))
    tiled = make_resamples(np.tile(levels["none"]["cluster"].to_numpy(dtype=object), 4), n_boot, STUDY_SEED)
    h2["synthetic (level)"] = np.array([spearmanr(values[i], lvl[i]).statistic for i in tiled])
    fams["H2 (regime c)"] = holm_intervals(h2, {k: ("lower_gt", 0.0) for k in h2})
    return fams


def compare_frozen(d: Data, fams: dict) -> list[dict]:
    frozen = pd.read_csv(d.p4 / "sequences.csv")
    check = []
    for fam, items in fams.items():
        for r in items:
            f = frozen[frozen.contrast == r["contrast"]]
            f = f[f.family.str.startswith(fam.split(" (")[0]) & (f.family.str.contains("regime c") | fam.startswith("H1"))]
            if fam.startswith("H3"):
                f = f[f.family.str.startswith("H3 LAC, primary (conditional")]
            for side in ("low_95", "high_95"):
                check.append({"family": fam, "contrast": r["contrast"], "side": side, "recomputed": r[side],
                              "frozen": float(f[side].iloc[0]), "abs_diff": abs(r[side] - float(f[side].iloc[0]))})
    return check


def b5d(d: Data, n_boot: int):
    """Table II with and without temperature. The precision of the saved logits is checked, H2 is computed with
    float32 logits (as evaluate.py) and with float64 logits, and the version without temperature is computed only
    if the version with temperature reproduces the frozen table within 1e-6."""
    precision = [logit_precision(d.p4 / "predictions" / n) for n in ("c__test.csv", "c__test_good_at_severe.csv")]
    checks, fams_with = {}, {}
    for f32 in (False, True):
        fams_with[f32] = table2(d, n_boot, True, f32)
        checks[f32] = compare_frozen(d, fams_with[f32])
    max_diff = {("float32" if k else "float64"): max(c["abs_diff"] for c in v) for k, v in checks.items()}
    use_f32 = max_diff["float32"] <= max_diff["float64"]
    dtype = "float32" if use_f32 else "float64"
    chosen = checks[use_f32]
    reproduced = len(chosen) == 20 and max(c["abs_diff"] for c in chosen) <= 1e-6
    rows = [{"temperature": True, "logits": dtype, "family": fam, **r} for fam, items in fams_with[use_f32].items() for r in items]
    if reproduced:
        rows += [{"temperature": False, "logits": dtype, "family": fam, **r}
                 for fam, items in table2(d, n_boot, False, use_f32).items() for r in items]
    check = [{"logits": "float32" if k else "float64", **c} for k, v in checks.items() for c in v]
    return rows, check, reproduced, {"logit_precision": precision, "max_abs_diff_by_logit_dtype": max_diff,
                                     "dtype_used": dtype, "tolerance": 1e-6}


def b6(d: Data, out: Path, log: dict) -> None:
    df = d.aptos
    y = df["label"].to_numpy().astype(int)
    s_strat = sets_for(d, df, "mondrian_pred")
    s_x = sets_for(d, df, "pred_x_class")
    saved = {"mondrian_pred": lib.parse_sets(df["set_lac_mondrian_pred"].tolist()), "pred_x_class": lib.parse_sets(df["set_lac_mondrian_pred_x_class"].tolist())}
    rows = []
    for stratum in ("Reject", "Usable"):
        m = (df["predicted_stratum"].to_numpy(dtype=object) == stratum) & (y == 1)
        miss_s, miss_x = (s_strat[:, 0] & ~s_strat[:, 1])[m], (s_x[:, 0] & ~s_x[:, 1])[m]
        b, c = int((miss_s & ~miss_x).sum()), int((~miss_s & miss_x).sum())
        rows.append({"dataset": "aptos2019", "predicted_stratum": stratum, "n_referable": int(m.sum()),
                     "missed_both": int((miss_s & miss_x).sum()), "missed_only_stratum": b, "missed_only_x_class": c,
                     "missed_neither": int((~miss_s & ~miss_x).sum()), "mcnemar_exact_two_sided_p": lib.mcnemar_exact(b, c),
                     "note": "complement of the pre-registered bootstrap, which it does not replace"})
    write(out, "B6_h4_mcnemar_exact.csv", rows)
    differ = {k: int((saved[k] != v).any(axis=1).sum()) for k, v in (("mondrian_pred", s_strat), ("pred_x_class", s_x))}
    if any(differ.values()):
        raise SystemExit(f"STOP: recomputed APTOS LAC sets differ from the saved ones: {differ}")
    log["B6"] = {"sets_differing_from_saved": differ}


def b7(d: Data, out: Path, log: dict) -> None:
    rows = []
    for lv in LEVELS:
        df = pd.read_csv(d.p4 / "predictions" / f"c__test_good_at_{lv}.csv", dtype={"predicted_stratum": object})
        counts = df["predicted_stratum"].value_counts()
        for s in STRATA:
            rows.append({"source": f"test Good degraded at {lv}", "predicted_stratum": s, "n": int(counts.get(s, 0)), "total": len(df),
                         "fraction": float(counts.get(s, 0) / len(df))})
    for e in STRATA:
        sub = d.test[d.test["eyeq"] == e]
        counts = sub["predicted_stratum"].value_counts()
        for s in STRATA:
            rows.append({"source": f"test real EyeQ {e}", "predicted_stratum": s, "n": int(counts.get(s, 0)), "total": len(sub),
                         "fraction": float(counts.get(s, 0) / len(sub))})
    write(out, "B7_quality_head_on_degraded.csv", rows)
    log["B7"] = {"rows": len(rows)}


def b8(d: Data, out: Path, log: dict) -> None:
    t = d.test
    y = t["label"].to_numpy().astype(int)
    covered = sets_for(d, t, "mondrian_pred")[np.arange(len(y)), y]
    eyeq = t["eyeq"].fillna("no EyeQ").to_numpy(dtype=object)
    rows = []
    for e in (*STRATA, "no EyeQ"):
        for s in STRATA:
            m = (eyeq == e) & (t["predicted_stratum"].to_numpy(dtype=object) == s)
            rows.append({"eyeq": e, "predicted": s, "n": int(m.sum()), "referable": int(y[m].sum()),
                         "coverage_mondrian_pred": float(covered[m].mean()) if m.any() else float("nan")})
    write(out, "B8a_confusion_eyeq_vs_predicted.csv", rows)
    g = []
    grades = d.manifest.loc[t["image"], "dr_grade"].to_numpy().astype(int)
    for e in ("all", *STRATA, "no EyeQ"):
        m = np.ones(len(t), bool) if e == "all" else eyeq == e
        for k in range(5):
            g.append({"dataset": "eyepacs_test", "eyeq": e, "grade": k, "n": int((grades[m] == k).sum()), "total": int(m.sum())})
    krause = pd.read_csv(d.data_root / "messidor2" / "krause_grades" / "messidor_data.csv")
    krause["image"] = krause["image_id"].map(lambda s: Path(s).stem)
    km = krause.set_index("image").loc[d.messidor["image"], "adjudicated_dr_grade"].astype(int).to_numpy()
    for k in range(5):
        g.append({"dataset": "messidor2", "eyeq": "", "grade": k, "n": int((km == k).sum()), "total": len(km)})
    for k in range(5):
        g.append({"dataset": "aptos2019", "eyeq": "", "grade": k, "n": int((d.aptos["diagnosis"].astype(int) == k).sum()), "total": len(d.aptos)})
    write(out, "B8b_grades.csv", g)
    rec = pd.read_csv(d.root / "preprocessed" / "eyepacs_512" / "records.csv", usecols=["image", "status"]).set_index("image")
    status = rec.loc[t["image"], "status"].to_numpy(dtype=object)
    c = []
    for e in ("all", *STRATA, "no EyeQ"):
        m = np.ones(len(t), bool) if e == "all" else eyeq == e
        for st in FALLBACK:
            c.append({"eyeq": e, "status": st, "n": int((status[m] == st).sum()), "total": int(m.sum())})
    write(out, "B8c_fallback_crops_test.csv", c)
    log["B8"] = {"fallback_total": int(np.isin(status, FALLBACK).sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True, help="evaluate.py output of the test run (with predictions/)")
    parser.add_argument("--seed-dir", action="append", default=[], help="NAME=DIR, evaluate.py output of an extra seed ensemble")
    parser.add_argument("--h4-dir", type=Path, required=True, help="evaluate_h4.py output (with predictions/)")
    parser.add_argument("--only", default="B1,B2,B3,B4,B5,B6,B7,B8")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    commit = os.environ.get("RETDX_GIT_COMMIT", "local")
    out = args.output_root / "phase4_extra" / commit[:8]
    out.mkdir(parents=True, exist_ok=True)
    seed_dirs = {k: Path(v) for k, v in (item.split("=", 1) for item in args.seed_dir)}
    d = Data(args.output_root, args.data_root, args.test_dir, seed_dirs, args.h4_dir)
    log = {"analysis_status": STATUS, "commit": commit, "image_tag": os.environ.get("RETDX_IMAGE_TAG", ""), "seed": SEED,
           "n_boot": args.n_boot, "reps": args.reps, "seconds": {}}
    todo = args.only.split(",")
    funcs = {"B1": lambda: b1(d, out, args.n_boot, log), "B2": lambda: b2(d, out, args.n_boot, log), "B3": lambda: b3(d, out, args.reps, log),
             "B4": lambda: b4(d, out, args.reps, log), "B5": lambda: b5(d, out, args.n_boot, log), "B6": lambda: b6(d, out, log),
             "B7": lambda: b7(d, out, log), "B8": lambda: b8(d, out, log)}
    for key in todo:
        start = time.time()
        funcs[key]()
        log["seconds"][key] = round(time.time() - start, 1)
        print(f"{key} done in {log['seconds'][key]} s", flush=True)
    previous = json.loads((out / "block_b_log.json").read_text()) if (out / "block_b_log.json").exists() else {}
    for key, value in previous.items():  # runs in parts share one log
        if key == "seconds":
            log["seconds"] = {**value, **log["seconds"]}
        elif key not in log:
            log[key] = value
    (out / "block_b_log.json").write_text(json.dumps(log, indent=1, default=str) + "\n")
    if not args.no_mlflow:
        import mlflow
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
        mlflow.set_tracking_uri(f"file:{args.output_root / 'mlruns'}")
        mlflow.set_experiment("p1_phase4_extra")
        with mlflow.start_run(run_name=f"block_B_{commit[:8]}"):
            mlflow.set_tags({"analysis_status": "exploratory_post_test", "git_commit": commit, "image_tag": log["image_tag"],
                             "analyses": args.only, "run_id": os.environ.get("RETDX_RUN_ID", "local")})
            mlflow.log_params({"seed": SEED, "n_boot": args.n_boot, "reps": args.reps})
            mlflow.log_artifact(str(out / "block_b_log.json"))
    if set(log["seconds"]) == set(funcs):
        (out / "_SUCCESS").write_text(json.dumps({"commit": commit, "analysis_status": STATUS}) + "\n")
    print(f"done output={out}")


if __name__ == "__main__":
    main()
