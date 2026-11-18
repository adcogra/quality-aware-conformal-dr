"""End-to-end evaluation of P1 (preregistration/analysis_plan_P1.md).

For each regime: ensemble of the given runs, temperature on calib_T, metrics by EyeQ stratum,
paired cluster-bootstrap intervals, conformal (LAC and APS; marginal, Mondrian-EyeQ and
Mondrian-predicted; with and without temperature; alpha 0.10 and 0.05) calibrated on calib_C,
coverage by stratum and class, uncertainty (ensemble and MC-dropout) against the retdeg level
and the EyeQ stratum, and the decision families: fixed sequences for H1 and H3 and Holm for
H2. H3 and H2 are decided on the regime-(c) ensemble; the same families are reported for the
other regimes as secondary. Secondary and sensitivity analyses of the plan, the external set
(Messidor-2) and the pose_stress set are optional. Per-image predictions are saved, so that
no analysis needs a second pass over the images.

**Only val unless --phase4**: the evaluation partition is val by default; test and Messidor-2
need --phase4 and are refused otherwise. A run on val is a dress rehearsal of the pipeline;
its numbers are not results for the paper. `--external-rehearsal N` runs the external path
on N train patients instead of Messidor-2.

Usage:
  python scripts/evaluate.py --output DIR --run a=RUN [--run a=RUN2 ...] --run b=RUN --run c=RUN
      [--mc c=RUN] [--eval val] [--n-boot 2000] [--levels] [--pose-stress] [--sensitivity]
      [--external messidor2 | --external-rehearsal N] [machine=... overrides]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from retdx.data.dataset import FundusDataset, load_table
from retdx.data.external import (as_external, duplicate_pairs, images_with_train_duplicate, load_candidate_pairs,
                                 load_messidor2)
from retdx.data.labels import QUALITY_ORDER
from retdx.eval.bootstrap import bootstrap_samples, fixed_sequence, holm_intervals, interval, make_resamples
from retdx.eval.calibration import ensemble_probability, fit_temperature, sigmoid
from retdx.eval.conformal import (calibrate, calibrate_class_conditional, coverage_report, missed_referable_rate,
                                  predict_sets, predict_sets_class_conditional)
from retdx.eval.inference import features_and_outputs, mc_dropout_logits
from retdx.eval.metrics import evaluate
from retdx.eval.secondary import encode_sets, jonckheere_terpstra, stratum_prevalence_score
from retdx.eval.uncertainty import decompose
from retdx.metrics.classification import roc_auc
from retdx.models.factory import create_model

REPO_ROOT = Path(__file__).resolve().parents[1]
STRATA = list(QUALITY_ORDER)
LEVELS = ("mild", "moderate", "severe")
ALPHA = 0.10                 # primary target coverage 0.90
ALPHAS = (0.10, 0.05)        # 0.05 is secondary
MC_PASSES = 30
PRIMARY_REGIME = "c"         # H3 is decided on the regime-(c) ensemble (plan, section 1)
LOW = "low (Usable+Reject)"  # "low quality" of H1, as pre-registered
EYEQ_ONLY = "eyeq_only"      # images with an EyeQ label
FALLBACK_CROPS = ("fallback_bbox", "fallback_full")


def parse_runs(items: list[str]) -> dict[str, list[Path]]:
    runs: dict[str, list[Path]] = {}
    for item in items or []:
        regime, path = item.split("=", 1)
        runs.setdefault(regime, []).append(Path(path))
    return runs


def clusters_for(table: pd.DataFrame) -> np.ndarray:
    """Patient, or the duplicate-linked group of patients (splits/duplicate_links_v3.csv);
    external tables bring their own `cluster` column."""
    if "cluster" in table.columns:
        return table["cluster"].astype(str).to_numpy()
    links = pd.read_csv(REPO_ROOT / "splits" / "duplicate_links_v3.csv", dtype=str)
    group = dict(zip(links["patient"], links["group"], strict=True))
    patients = "e" + table["patient"].astype(str)
    return patients.map(lambda p: group.get(p, p)).to_numpy()


def infer(run: Path, tables: dict[str, pd.DataFrame], cfg, device, cache: Path, mc: bool = False) -> dict:
    """Outputs of one run on every table (and on the degraded evaluation Good images)."""
    cache.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(run / "checkpoints" / "best.pt", map_location="cpu")
    quality = any(key.startswith("quality_head") for key in checkpoint["model"])
    model = create_model(cfg.backbone, pretrained=False, quality_head=quality).to(device)
    model.load_state_dict(checkpoint["model"])
    out = {}
    for name, table in tables.items():
        target = cache / f"{name}.npz"
        if target.exists():
            out[name] = dict(np.load(target))
            if len(out[name]["logit"]) != len(table):
                raise ValueError(f"{target} was cached for another table; use a new output directory.")
            continue
        loader = DataLoader(FundusDataset(table, cfg.size, None), batch_size=64, num_workers=cfg.workers)
        result = features_and_outputs(model, loader, device)
        order = np.argsort(result["index"])
        result = {key: value[order] for key, value in result.items()}
        np.savez(target, **{k: v for k, v in result.items()})
        out[name] = result
    # The dropout rate is not in the state dict: the MC-dropout models were trained with mc_dropout_p.
    return {"outputs": out, "head": model.head.cpu(), "p": float(cfg.mc_dropout_p) if mc else 0.0, "epoch": int(checkpoint["epoch"])}


def stratum_mask(strata: np.ndarray, stratum: str | None) -> np.ndarray:
    if stratum is None:
        return np.ones(len(strata), dtype=bool)
    if stratum == LOW:
        return np.isin(strata, ["Usable", "Reject"])
    if stratum == EYEQ_ONLY:
        return np.array([s is not None for s in strata])
    return strata == stratum


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="REGIME=RUN_DIR, repeated for ensemble members")
    parser.add_argument("--mc", action="append", default=[], help="REGIME=RUN_DIR of the MC-dropout model")
    parser.add_argument("--eval", default="val")
    parser.add_argument("--phase4", action="store_true", help="Required to evaluate on test or Messidor-2 (final evaluation only)")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--levels", action="store_true", help="Also evaluate the eval Good images degraded by retdeg")
    parser.add_argument("--pose-stress", action="store_true", help="Also evaluate the eval Good images under pose_stress")
    parser.add_argument("--sensitivity", action="store_true", help="Sensitivity analyses of the plan (section 4)")
    parser.add_argument("--external", choices=["messidor2"], help="External test set (needs --phase4)")
    parser.add_argument("--external-rehearsal", type=int, default=0,
                        help="Rehearse the external path on this many train patients (no Messidor-2)")
    parser.add_argument("--candidate-pairs", type=Path, help="Pairs of the duplicate audit (default: under output_root)")
    parser.add_argument("--h2-regime", default="c", help="Regime whose ensemble enters the primary H2 family")
    parser.add_argument("--h1-margin", type=float, default=0.01, help="H1 non-inferiority margin in Good (AUC)")
    parser.add_argument("--h3-delta", type=float, default=0.03,
                        help="H3b non-inferiority margin, fixed by the power analysis (plan, section 3.1)")
    parser.add_argument("--seed", type=int, default=20261111)
    args, overrides = parser.parse_known_args()
    if args.external and args.external_rehearsal:
        parser.error("--external and --external-rehearsal exclude each other")
    with initialize_config_dir(config_dir=str(REPO_ROOT / "configs"), version_base=None):
        cfg = compose(config_name="train", overrides=overrides)
    started = time.time()
    timings: dict[str, float] = {}

    def lap(name: str, since: float) -> float:
        timings[name] = round(time.time() - since, 1)
        return time.time()

    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    ev_name = args.eval

    common = {"manifest": cfg.data.manifest, "records": cfg.data.records, "expected_sha256": cfg.data.manifest_sha256,
              "image_root": cfg.data.image_root, "partition_column": cfg.data.partition_column, "phase4": args.phase4}
    tables = {name: load_table(partitions=(name,), **common).reset_index(drop=True) for name in ("calib_T", "calib_C", ev_name)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_root = Path(cfg.machine.output_root)
    pairs = None
    if args.sensitivity or args.external:
        pairs = load_candidate_pairs(args.candidate_pairs or output_root / "audit" / "duplicates_v3" / "candidate_pairs_v2.csv")

    # Deterministic degraded sets, built once and read by every model (retdx.eval.degraded_set).
    mark = time.time()
    degraded, pose_set, level_tables, pose_tables = {}, {}, {}, {}
    good = tables[ev_name][tables[ev_name]["quality"] == "Good"].reset_index(drop=True)
    if args.levels or args.pose_stress:
        from retdx.eval.degraded_set import MANIFEST, build_degraded_set
    if args.levels:
        set_dir = out_dir / f"degraded_{ev_name}_good_seed{args.seed}"
        files, set_sha = build_degraded_set(good["image"].tolist(), [Path(p) for p in good["destination"]], LEVELS,
                                            set_dir, args.seed, cfg.size, device)
        level_manifest = pd.read_csv(set_dir / MANIFEST)
        degraded = {"dir": str(set_dir), "manifest_sha256": set_sha,
                    "visible_fraction_mean": level_manifest.groupby("level")["visible_fraction"].mean().round(4).to_dict(),
                    "visible_fraction_below_half": level_manifest.groupby("level")["visible_fraction"].apply(lambda v: float((v < 0.5).mean())).round(4).to_dict()}
        level_tables["none"] = f"{ev_name}_good@none"
        tables[level_tables["none"]] = good
        for level in LEVELS:
            level_tables[level] = f"{ev_name}_good@{level}"
            tables[level_tables[level]] = good.assign(destination=[str(f) for f in files[level]])
    if args.pose_stress:
        pose_dir = out_dir / f"pose_stress_{ev_name}_good_seed{args.seed}"
        files, pose_sha = build_degraded_set(good["image"].tolist(), [Path(p) for p in good["destination"]], LEVELS,
                                             pose_dir, args.seed, cfg.size, device, config="pose_stress", record_pose=True)
        pose_manifest = pd.read_csv(pose_dir / MANIFEST)
        pose_set = {"dir": str(pose_dir), "manifest_sha256": pose_sha,
                    "visible_fraction_mean": pose_manifest.groupby("level")["visible_fraction"].mean().round(4).to_dict()}
        for level in LEVELS:
            pose_tables[level] = f"{ev_name}_good@pose_{level}"
            tables[pose_tables[level]] = good.assign(destination=[str(f) for f in files[level]])
    mark = lap("degraded_sets", mark)

    # External set: Messidor-2 (final evaluation only) or a rehearsal on train patients.
    external = None
    if args.external == "messidor2":
        root = Path(cfg.machine.messidor2_root)
        tables["messidor2"] = load_messidor2(output_root / "preprocessed" / "messidor2_512" / "records.csv",
                                             root / "krause_grades" / "messidor_data.csv", root / "messidor-2.csv",
                                             duplicate_pairs(pairs, "messidor2"), phase4=args.phase4)
        external = "messidor2"
    elif args.external_rehearsal:
        train = load_table(partitions=("train",), **common)
        tables["external_rehearsal"] = as_external(train, args.external_rehearsal, args.seed)
        external = "external_rehearsal"

    runs, mc_runs = parse_runs(args.run), parse_runs(args.mc)
    inferred = {regime: [infer(run, tables, cfg, device, out_dir / "cache" / regime / run.name) for run in paths]
                for regime, paths in runs.items()}
    mc = {regime: infer(paths[0], tables, cfg, device, out_dir / "cache" / f"{regime}_mc" / paths[0].name, mc=True)
          for regime, paths in mc_runs.items()}
    mark = lap("inference", mark)

    y = {name: t["referable"].to_numpy().astype(int) for name, t in tables.items()}
    eyeq = {name: t["quality"].astype(object).where(t["quality"].notna(), None).to_numpy() for name, t in tables.items()}
    clusters = {name: clusters_for(t) for name, t in tables.items()}
    n_ev = len(tables[ev_name])

    # Resamples computed once per set: every statistic of a set uses the same ones (paired).
    resample_cache: dict = {}

    def resamples_of(name: str, with_calibration: bool = False, tile: int = 1):
        key = (name, with_calibration, tile)
        if key not in resample_cache:
            cl = np.tile(clusters[name], tile)
            resample_cache[key] = make_resamples(cl, args.n_boot, args.seed, clusters["calib_C"] if with_calibration else None)
        return resample_cache[key]

    def boot(statistic, name: str, tile: int = 1) -> np.ndarray:
        return bootstrap_samples(statistic, None, resamples=resamples_of(name, tile=tile))

    # Stratum predicted by the quality head of regime (c): mean softmax over its members.
    predicted = {}
    if "c" in inferred:
        for name in tables:
            logits = np.stack([m["outputs"][name]["quality_logits"] for m in inferred["c"]])
            soft = np.exp(logits - logits.max(axis=2, keepdims=True))
            soft /= soft.sum(axis=2, keepdims=True)
            predicted[name] = np.array(STRATA, dtype=object)[soft.mean(axis=0).argmax(axis=1)]

    rows_metrics, rows_auc, rows_diff, rows_cov, rows_unc, rows_sens, rows_pose, rows_ext, families = [], [], [], [], [], [], [], [], {}
    probs, temperatures, member_logits, unc_ens = {}, {}, {}, {}
    for regime, members in inferred.items():
        logits = {name: np.stack([m["outputs"][name]["logit"] for m in members]) for name in tables}
        member_logits[regime] = logits
        temperatures[regime] = fit_temperature(logits["calib_T"], y["calib_T"])
        for ts in (True, False):
            t = temperatures[regime] if ts else 1.0
            probs[(regime, ts)] = {name: ensemble_probability(logits[name], t) for name in tables}
        # Metrics by stratum, with and without temperature; "eyeq_only" drops images without EyeQ.
        for ts in (True, False):
            p = probs[(regime, ts)][ev_name]
            for stratum, values in evaluate(y[ev_name], p, eyeq[ev_name]).items():
                rows_metrics.append({"regime": regime, "set": ev_name, "temperature": ts, "stratum": stratum, **values})
            has_eyeq = stratum_mask(eyeq[ev_name], EYEQ_ONLY)
            rows_metrics.append({"regime": regime, "set": ev_name, "temperature": ts, "stratum": EYEQ_ONLY,
                                 **evaluate(y[ev_name][has_eyeq], p[has_eyeq])["all"]})
        # Uncertainty of the ensemble (with temperature on each member), on every table.
        unc_ens[regime] = {name: decompose(sigmoid(logits[name] / temperatures[regime])) for name in tables}
        unc = unc_ens[regime][ev_name]
        for stratum in [None, *STRATA, LOW]:
            mask = stratum_mask(eyeq[ev_name], stratum)
            rows_unc.append({"regime": regime, "source": f"ensemble_{len(members)}", "set": ev_name, "stratum": stratum or "all",
                             **{k: float(unc[k][mask].mean()) for k in ("total", "aleatoric", "epistemic")}, "n": int(mask.sum())})
    unc_mc = {regime: {name: decompose(sigmoid(mc_dropout_logits(model["head"], model["outputs"][name]["features"],
                                                                 p=model["p"], passes=MC_PASSES, seed=args.seed)))
                       for name in tables} for regime, model in mc.items()}
    mark = lap("probabilities", mark)

    # Paired bootstrap of AUC by stratum and of the differences between regimes (same resamples).
    def auc_stat(name: str, p: np.ndarray, mask: np.ndarray):
        labels = y[name]
        return lambda index: roc_auc(labels[index][mask[index]], p[index][mask[index]])

    auc_samples = {}
    for regime in inferred:
        p = probs[(regime, True)][ev_name]
        for stratum in [None, *STRATA, LOW, EYEQ_ONLY]:
            mask = stratum_mask(eyeq[ev_name], stratum)
            samples = boot(auc_stat(ev_name, p, mask), ev_name)
            auc_samples[(regime, stratum)] = samples
            low, high = interval(samples)
            rows_auc.append({"regime": regime, "set": ev_name, "stratum": stratum or "all", "auc": roc_auc(y[ev_name][mask], p[mask]),
                             "low": low, "high": high, "n": int(mask.sum()), "positives": int(y[ev_name][mask].sum())})
    # Atajo de calidad: a trivial classifier that only knows the EyeQ stratum (prevalence in calib_C).
    trivial = stratum_prevalence_score(eyeq["calib_C"], y["calib_C"], eyeq[ev_name])
    for stratum in [EYEQ_ONLY, LOW]:
        mask = stratum_mask(eyeq[ev_name], stratum) & ~np.isnan(trivial)
        low, high = interval(boot(auc_stat(ev_name, np.nan_to_num(trivial), mask), ev_name))
        rows_auc.append({"regime": "trivial_quality", "set": ev_name, "stratum": stratum, "auc": roc_auc(y[ev_name][mask], trivial[mask]),
                         "low": low, "high": high, "n": int(mask.sum()), "positives": int(y[ev_name][mask].sum())})
    # H1, fixed sequence with the models fixed (plan, section 3): (b) gain in Usable+Reject -> (b)
    # non-inferior in Good -> the same for (c). Paired: the same patient resamples for every regime.
    h1 = []
    for other in ("b", "c"):
        if other in inferred and "a" in inferred:
            h1.append((f"{other}-a Usable+Reject (gain)", auc_samples[(other, LOW)] - auc_samples[("a", LOW)], "lower_gt", 0.0))
            h1.append((f"{other}-a Good (non-inferiority)", auc_samples[(other, "Good")] - auc_samples[("a", "Good")], "lower_gt",
                       -args.h1_margin))
    if h1:
        families["H1 (fixed sequence)"] = fixed_sequence(h1)
    # Secondary: every difference between regimes in every stratum, unadjusted.
    for other, base in (("b", "a"), ("c", "a"), ("c", "b")):
        if other in inferred and base in inferred:
            for stratum in [None, *STRATA, LOW, EYEQ_ONLY]:
                diff = auc_samples[(other, stratum)] - auc_samples[(base, stratum)]
                low, high = interval(diff)
                mask = stratum_mask(eyeq[ev_name], stratum)
                point = roc_auc(y[ev_name][mask], probs[(other, True)][ev_name][mask]) - roc_auc(y[ev_name][mask], probs[(base, True)][ev_name][mask])
                rows_diff.append({"contrast": f"{other}-{base}", "set": ev_name, "stratum": stratum or "all", "difference": point,
                                  "low": low, "high": high, "exploratory": True})
    # Secondary: AUC on the eval Good images at each synthetic level (same images, degraded).
    for regime in inferred:
        for level, name in level_tables.items():
            p = probs[(regime, True)][name]
            mask = np.ones(len(p), dtype=bool)
            low, high = interval(boot(auc_stat(name, p, mask), name))
            rows_auc.append({"regime": regime, "set": name, "stratum": f"Good@{level}", "auc": roc_auc(y[name], p), "low": low,
                             "high": high, "n": len(p), "positives": int(y[name].sum())})
    mark = lap("auc_bootstrap", mark)

    # Conformal: thresholds on calib_C, sets on a target table, coverage by stratum and class.
    thresholds_store, sets_store = {}, {}

    def conformal(regime: str, target: str, report_strata: np.ndarray | None, eyeq_grouping: bool) -> None:
        """Rows of coverage for one regime and target table. Keeps the alpha = 0.10 sets with temperature."""
        groupings = {"marginal": None}
        if eyeq_grouping:
            groupings["mondrian_eyeq"] = eyeq
        if predicted:
            groupings["mondrian_pred"] = predicted

        def subset_mask(name: str) -> np.ndarray:
            if name.startswith("group_") and report_strata is not None:
                return report_strata == name.split("_")[1]
            return np.ones(len(y[target]), dtype=bool)

        for ts in (True, False):
            pc, pe = probs[(regime, ts)]["calib_C"], probs[(regime, ts)][target]
            for alpha in ALPHAS:
                for method in ("lac", "aps"):
                    for grouping, groups in groupings.items():
                        gc = None if groups is None else groups["calib_C"]
                        keep_c = np.ones(len(pc), dtype=bool) if gc is None else np.array([g is not None for g in gc])
                        yc = y["calib_C"][keep_c]
                        ge = None if groups is None else groups[target]
                        thresholds = calibrate(method, pc[keep_c], yc, alpha, None if gc is None else gc[keep_c], seed=args.seed)
                        sets = predict_sets(method, pe, thresholds, ge, seed=args.seed + 1)
                        # Exploratory, added after the dress rehearsal on val: the same grouping made
                        # label-conditional (stratum x class), with the calibration size of each cell.
                        cc_thresholds = calibrate_class_conditional(method, pc[keep_c], yc, alpha, None if gc is None else gc[keep_c],
                                                                    seed=args.seed)
                        cc_sets = predict_sets_class_conditional(method, pe, cc_thresholds, ge, seed=args.seed + 1)
                        for label, used, exploratory in ((grouping, sets, False), (f"{grouping}_x_class", cc_sets, True)):
                            for name, values in coverage_report(used, y[target], report_strata).items():
                                stratum = name.split("_")[1] if name.startswith("group_") else None
                                in_stratum = np.ones(len(yc), dtype=bool) if gc is None or stratum is None else gc[keep_c] == stratum
                                rows_cov.append({"regime": regime, "set": target, "temperature": ts, "alpha": alpha, "method": method,
                                                 "grouping": label, "subset": name, **values,
                                                 "n_calib_stratum": int(in_stratum.sum()),
                                                 "n_calib_class_0": int((in_stratum & (yc == 0)).sum()),
                                                 "n_calib_class_1": int((in_stratum & (yc == 1)).sum()),
                                                 "missed_referable_rate": missed_referable_rate(used, y[target], subset_mask(name)),
                                                 "exploratory": exploratory or alpha != ALPHA})
                            if ts and alpha == ALPHA:
                                sets_store[(regime, target, method, label)] = used
                        if ts and alpha == ALPHA:
                            thresholds_store[(regime, method, grouping)] = dict(thresholds)
                            thresholds_store[(regime, method, f"{grouping}_x_class")] = {f"{k[0]}|{k[1]}": v for k, v in cc_thresholds.items()}

    for regime in inferred:
        conformal(regime, ev_name, eyeq[ev_name], eyeq_grouping=True)
    mark = lap("conformal", mark)

    # H3, fixed sequence (plan, section 3): H3a marginal under-covers -> H3b Mondrian-EyeQ non-inferior
    # -> H3c Mondrian-predicted non-inferior, in Reject. LAC decides; APS is a secondary family. The
    # primary estimand is conditional on calib_C; the version with calib_C resampled is secondary.
    # Decided on the regime-(c) ensemble; the same sequences of the other regimes are secondary.
    reject = eyeq[ev_name] == "Reject"
    for regime in inferred:
        pc, pe = probs[(regime, True)]["calib_C"], probs[(regime, True)][ev_name]
        conditional_samples, resampled_samples = {"lac": {}, "aps": {}}, {"lac": {}, "aps": {}}
        for method in ("lac", "aps"):
            for grouping, groups in (("marginal", None), ("mondrian_eyeq", eyeq), ("mondrian_pred", predicted or None)):
                if grouping == "mondrian_pred" and not predicted:
                    continue
                gc = None if groups is None else groups["calib_C"]
                ge = None if groups is None else groups[ev_name]
                keep_c = np.ones(len(pc), dtype=bool) if gc is None else np.array([g is not None for g in gc])
                covered = sets_store[(regime, ev_name, method, grouping)][np.arange(n_ev), y[ev_name]]  # calibration fixed

                def conditional(index, covered=covered):
                    idx = index[reject[index]]
                    return float(covered[idx].mean()) if len(idx) else float("nan")

                def coverage(index, calib_index, method=method, gc=gc, ge=ge, keep_c=keep_c, pc=pc, pe=pe):
                    ci = calib_index[keep_c[calib_index]]
                    th = calibrate(method, pc[ci], y["calib_C"][ci], ALPHA, None if gc is None else gc[ci], seed=args.seed)
                    idx = index[reject[index]]
                    s = predict_sets(method, pe[idx], th, None if ge is None else ge[idx], seed=args.seed + 1)
                    return float(s[np.arange(len(idx)), y[ev_name][idx]].mean()) if len(idx) else float("nan")

                conditional_samples[method][grouping] = boot(conditional, ev_name)
                resampled_samples[method][grouping] = bootstrap_samples(coverage, None, calibration_clusters=clusters["calib_C"],
                                                                        resamples=resamples_of(ev_name, with_calibration=True))
        role = "primary regime" if regime == PRIMARY_REGIME else "secondary regime"
        for samples, estimand in ((conditional_samples, "conditional on calib_C"), (resampled_samples, "calib_C resampled, secondary")):
            for method, label in (("lac", "LAC, primary"), ("aps", "APS, secondary")):
                s = samples[method]
                steps = [("H3a marginal", s["marginal"], "upper_lt", 1 - ALPHA),
                         ("H3b mondrian_eyeq", s["mondrian_eyeq"], "lower_ge", 1 - ALPHA - args.h3_delta)]
                if "mondrian_pred" in s:
                    steps.append(("H3c mondrian_pred", s["mondrian_pred"], "lower_ge", 1 - ALPHA - args.h3_delta))
                rows = fixed_sequence(steps)
                for row in rows:  # descriptive only, not a criterion
                    row["includes_090_95_descriptive"] = row["low_95"] <= 1 - ALPHA <= row["high_95"]
                families[f"H3 {label} ({estimand}; regime {regime}, {role})"] = rows
    mark = lap("h3_bootstrap", mark)

    # H2: epistemic uncertainty against the retdeg level (eval Good) and the real EyeQ stratum. The
    # primary family is the regime-(c) ensemble; the other regimes and MC-dropout are secondary.
    real_mask = stratum_mask(eyeq[ev_name], EYEQ_ONLY)
    order = np.array([QUALITY_ORDER.get(q, -1) for q in eyeq[ev_name]])
    good_reject = np.isin(eyeq[ev_name], ["Good", "Reject"])
    for regime in inferred:
        sources = [(f"ensemble_{len(inferred[regime])}", unc_ens[regime])] if len(inferred[regime]) > 1 else []
        if regime in unc_mc:
            sources.append(("mc_dropout", unc_mc[regime]))
        for source, unc in sources:
            is_ensemble = source != "mc_dropout"
            h2 = {}
            e_real, a_real = unc[ev_name]["epistemic"], unc[ev_name]["aleatoric"]

            def rho_real(index, values=e_real):
                keep = index[real_mask[index]]
                return spearmanr(values[keep], order[keep]).statistic

            def rho_diff(index, e_real=e_real, a_real=a_real):
                keep = index[real_mask[index]]
                return spearmanr(e_real[keep], order[keep]).statistic - spearmanr(a_real[keep], order[keep]).statistic

            everything = np.arange(n_ev)
            for label, statistic, key in (("spearman_eyeq", rho_real, "real (EyeQ)"),
                                          ("spearman_eyeq_epistemic_minus_aleatoric", rho_diff, "epistemic minus aleatoric (EyeQ)")):
                samples = boot(statistic, ev_name)
                low, high = interval(samples)
                rows_unc.append({"regime": regime, "source": source, "set": label, "stratum": "all",
                                 "epistemic": float(statistic(everything)), "low": low, "high": high, "n": int(real_mask.sum())})
                h2[key] = samples
            # Robustness: Jonckheere-Terpstra trend and AUROC of each uncertainty for Reject against Good.
            trend = jonckheere_terpstra(e_real[real_mask], order[real_mask])
            rows_unc.append({"regime": regime, "source": source, "set": "jonckheere_eyeq", "stratum": "all", "epistemic": trend["z"],
                             "p_increasing": trend["p_increasing"], "n": int(real_mask.sum())})
            for kind in ("epistemic", "aleatoric", "total"):
                rows_unc.append({"regime": regime, "source": source, "set": "auroc_reject_vs_good", "stratum": kind,
                                 "epistemic": roc_auc((eyeq[ev_name][good_reject] == "Reject").astype(int), unc[ev_name][kind][good_reject]),
                                 "n": int(good_reject.sum())})
            if level_tables:
                names = [level_tables[lv] for lv in ("none", *LEVELS)]
                values = np.concatenate([unc[name]["epistemic"] for name in names])
                level = np.repeat(np.arange(4), len(good))
                samples = boot(lambda index, values=values: spearmanr(values[index], level[index]).statistic, names[0], tile=4)
                low, high = interval(samples)
                rows_unc.append({"regime": regime, "source": source, "set": "spearman_level", "stratum": "Good",
                                 "epistemic": float(spearmanr(values, level).statistic), "low": low, "high": high, "n": int(len(values))})
                h2["synthetic (level)"] = samples
                trend = jonckheere_terpstra(values, level)
                rows_unc.append({"regime": regime, "source": source, "set": "jonckheere_level", "stratum": "Good", "epistemic": trend["z"],
                                 "p_increasing": trend["p_increasing"], "n": int(len(values))})
                for k, lv in enumerate(("none", *LEVELS)):
                    rows_unc.append({"regime": regime, "source": source, "set": f"level_{lv}", "stratum": "Good",
                                     "epistemic": float(values[level == k].mean()), "n": int((level == k).sum())})
                # Trend against the lost share of retina, over the three degraded levels.
                lost_by_level = 1 - level_manifest.set_index(["level", "image"])["visible_fraction"]
                lost = np.concatenate([lost_by_level.loc[lv].reindex(good["image"]).to_numpy() for lv in LEVELS])
                degraded_values = values[len(good):]
                low, high = interval(boot(lambda index, v=degraded_values, lost=lost: spearmanr(v[index], lost[index]).statistic,
                                          names[0], tile=3))
                rows_unc.append({"regime": regime, "source": source, "set": "spearman_lost_retina", "stratum": "Good degraded",
                                 "epistemic": float(spearmanr(degraded_values, lost).statistic), "low": low, "high": high,
                                 "n": int(len(lost))})
            if is_ensemble:
                role = "primary" if regime == args.h2_regime else "secondary regime"
                families[f"H2 (regime {regime}, {role})"] = holm_intervals(h2, {k: ("lower_gt", 0.0) for k in h2})
    mark = lap("h2", mark)

    # pose_stress (secondary): performance, coverage and uncertainty against the pose errors.
    if pose_tables:
        pose_index = pose_manifest.set_index(["level", "image"])
        per_level = {lv: pose_index.loc[lv].reindex(good["image"]) for lv in LEVELS}
        magnitude = {
            "lateral_offset_mm": np.concatenate([np.hypot(per_level[lv]["delta_x_mm"], per_level[lv]["delta_y_mm"]) for lv in LEVELS]),
            "distance_error_mm": np.concatenate([per_level[lv]["delta_d_mm"].abs() for lv in LEVELS]),
            "tilt_deg": np.concatenate([np.hypot(per_level[lv]["theta_x_deg"], per_level[lv]["theta_y_deg"]) for lv in LEVELS]),
            "pupil_mm": np.concatenate([per_level[lv]["pupil_mm"] for lv in LEVELS]),
            "lost_retina": np.concatenate([1 - per_level[lv]["visible_fraction"] for lv in LEVELS]),
        }
        first = pose_tables[LEVELS[0]]
        for regime in inferred:
            for level, name in pose_tables.items():
                p = probs[(regime, True)][name]
                low, high = interval(boot(auc_stat(name, p, np.ones(len(p), dtype=bool)), name))
                row = {"regime": regime, "level": level, "n": len(p), "auc": roc_auc(y[name], p), "auc_low": low, "auc_high": high,
                       "visible_fraction_mean": float(per_level[level]["visible_fraction"].mean()),
                       "epistemic_mean": float(unc_ens[regime][name]["epistemic"].mean()),
                       "aleatoric_mean": float(unc_ens[regime][name]["aleatoric"].mean())}
                for grouping in ("marginal", "mondrian_pred"):
                    if (regime, "lac", grouping) not in thresholds_store:
                        continue
                    groups = None if grouping == "marginal" else predicted[name]
                    s = predict_sets("lac", p, thresholds_store[(regime, "lac", grouping)], groups, seed=args.seed + 1)
                    report = coverage_report(s, y[name])
                    row |= {f"lac_{grouping}_coverage": report["all"]["coverage"], f"lac_{grouping}_class_1": report["class_1"]["coverage"],
                            f"lac_{grouping}_mean_size": report["all"]["mean_size"],
                            f"lac_{grouping}_missed_referable": missed_referable_rate(s, y[name])}
                rows_pose.append(row)
            if len(inferred[regime]) > 1:
                values = np.concatenate([unc_ens[regime][pose_tables[lv]]["epistemic"] for lv in LEVELS])
                for key, x in magnitude.items():
                    x = np.asarray(x, dtype=float)
                    low, high = interval(boot(lambda index, x=x, values=values: spearmanr(values[index], x[index]).statistic, first, tile=3))
                    rows_pose.append({"regime": regime, "level": "all", "n": len(x), "against": key,
                                      "spearman_epistemic": float(spearmanr(values, x).statistic), "spearman_low": low, "spearman_high": high})
    mark = lap("pose_stress", mark)

    # Sensitivity (plan, section 4): the main quantities without problematic crops and without
    # images with a possible duplicate in train. Descriptive.
    if args.sensitivity:
        images = tables[ev_name]["image"].astype(str)
        variants = {"exclude_fallback_crops": ~tables[ev_name]["status"].isin(FALLBACK_CROPS).to_numpy()}
        for cells in (12, 16):
            flagged = images_with_train_duplicate(pairs, ev_name, cells)
            variants[f"exclude_train_duplicates_{cells}_cells"] = ~images.isin(flagged).to_numpy()
        for variant, keep in variants.items():
            base = {"variant": variant, "set": ev_name, "n_excluded": int((~keep).sum())}
            kept_auc = {}
            for regime in inferred:
                p = probs[(regime, True)][ev_name]
                for stratum in [None, "Good", LOW]:
                    mask = stratum_mask(eyeq[ev_name], stratum) & keep
                    kept_auc[(regime, stratum)] = boot(auc_stat(ev_name, p, mask), ev_name)
                    low, high = interval(kept_auc[(regime, stratum)])
                    rows_sens.append({**base, "quantity": "auc", "regime": regime, "stratum": stratum or "all",
                                      "value": roc_auc(y[ev_name][mask], p[mask]), "low": low, "high": high, "n": int(mask.sum())})
                for grouping in ("marginal", "mondrian_eyeq", "mondrian_pred"):
                    if (regime, ev_name, "lac", grouping) in sets_store:
                        mask = reject & keep
                        covered = sets_store[(regime, ev_name, "lac", grouping)][np.arange(n_ev), y[ev_name]]
                        low, high = interval(boot(lambda index, covered=covered, mask=mask: float(covered[index][mask[index]].mean())
                                                  if mask[index].any() else float("nan"), ev_name))
                        rows_sens.append({**base, "quantity": f"lac_coverage_{grouping}", "regime": regime, "stratum": "Reject",
                                          "value": float(covered[mask].mean()), "low": low, "high": high, "n": int(mask.sum())})
            for other in ("b", "c"):
                if other in inferred and "a" in inferred:
                    for stratum in ["Good", LOW]:
                        mask = stratum_mask(eyeq[ev_name], stratum) & keep
                        low, high = interval(kept_auc[(other, stratum)] - kept_auc[("a", stratum)])
                        point = roc_auc(y[ev_name][mask], probs[(other, True)][ev_name][mask]) - roc_auc(y[ev_name][mask], probs[("a", True)][ev_name][mask])
                        rows_sens.append({**base, "quantity": "auc_difference", "regime": f"{other}-a", "stratum": stratum,
                                          "value": point, "low": low, "high": high, "n": int(mask.sum())})
    mark = lap("sensitivity", mark)

    # External set: marginal metrics, strata predicted by the head of (c), thresholds of calib_C.
    if external:
        ext_strata = predicted.get(external)
        extra = tables[external]["duplicate_extra"].to_numpy()
        for regime in inferred:
            for ts in (True, False):
                for stratum, values in evaluate(y[external], probs[(regime, ts)][external], ext_strata).items():
                    rows_metrics.append({"regime": regime, "set": external, "temperature": ts,
                                         "stratum": stratum if stratum == "all" else f"predicted_{stratum}", **values})
            p = probs[(regime, True)][external]
            for variant, keep in (("all", np.ones(len(p), dtype=bool)), ("one_image_per_duplicate", ~extra)):
                low, high = interval(boot(auc_stat(external, p, keep), external))
                rows_ext.append({"regime": regime, "set": external, "variant": variant, "quantity": "auc", "value": roc_auc(y[external][keep], p[keep]),
                                 "low": low, "high": high, "n": int(keep.sum()), "positives": int(y[external][keep].sum())})
            conformal(regime, external, ext_strata, eyeq_grouping=False)
            for grouping in ("marginal", "mondrian_pred"):
                if (regime, external, "lac", grouping) in sets_store:
                    covered = sets_store[(regime, external, "lac", grouping)][np.arange(len(p)), y[external]]
                    low, high = interval(boot(lambda index, covered=covered: float(covered[index].mean()), external))
                    rows_ext.append({"regime": regime, "set": external, "variant": "all", "quantity": f"lac_coverage_{grouping}",
                                     "value": float(covered.mean()), "low": low, "high": high, "n": len(p), "positives": int(y[external].sum())})
            unc = unc_ens[regime][external]
            rows_unc.append({"regime": regime, "source": f"ensemble_{len(inferred[regime])}", "set": external, "stratum": "all",
                             **{k: float(unc[k].mean()) for k in ("total", "aleatoric", "epistemic")}, "n": len(p)})
        for other, base in (("b", "a"), ("c", "a"), ("c", "b")):
            if other in inferred and base in inferred:
                everything = np.ones(len(y[external]), dtype=bool)
                diff = boot(auc_stat(external, probs[(other, True)][external], everything), external) \
                    - boot(auc_stat(external, probs[(base, True)][external], everything), external)
                low, high = interval(diff)
                rows_diff.append({"contrast": f"{other}-{base}", "set": external, "stratum": "all",
                                  "difference": roc_auc(y[external], probs[(other, True)][external]) - roc_auc(y[external], probs[(base, True)][external]),
                                  "low": low, "high": high, "exploratory": True})
    mark = lap("external", mark)

    # Inputs of the H1 power analysis, estimated here (val only): AUC in Good and the within-class
    # correlation of the scores of (a) and (b) (mean member logit, with temperature).
    h1_inputs = {}
    if "a" in inferred and "b" in inferred:
        is_good = eyeq[ev_name] == "Good"
        score = {r: member_logits[r][ev_name].mean(axis=0) / temperatures[r] for r in ("a", "b")}
        corr = [np.corrcoef(score["a"][is_good & (y[ev_name] == c)], score["b"][is_good & (y[ev_name] == c)])[0, 1] for c in (0, 1)]
        weights = [int((is_good & (y[ev_name] == c)).sum()) for c in (0, 1)]
        h1_inputs = {"auc_good": {r: roc_auc(y[ev_name][is_good], probs[(r, True)][ev_name][is_good]) for r in ("a", "b")},
                     "within_class_corr": float(np.average(corr, weights=weights)), "corr_by_class": [float(c) for c in corr],
                     "n_good": int(is_good.sum())}

    # Per-image predictions of every regime on every table: nothing needs a second pass over the images.
    predictions = out_dir / "predictions"
    predictions.mkdir(exist_ok=True)
    for regime in inferred:
        for name, table in tables.items():
            frame = pd.DataFrame({"image": table["image"].astype(str), "label": y[name], "eyeq": eyeq[name],
                                  "predicted_stratum": predicted[name] if predicted else None, "cluster": clusters[name],
                                  "p_temperature": probs[(regime, True)][name], "p_raw": probs[(regime, False)][name]})
            for k, row in enumerate(member_logits[regime][name]):
                frame[f"logit_member{k}"] = row
            for kind in ("total", "aleatoric", "epistemic"):
                frame[kind] = unc_ens[regime][name][kind]
            if regime in unc_mc:
                frame["p_mc_dropout"] = unc_mc[regime][name]["mean"]
                for kind in ("total", "aleatoric", "epistemic"):
                    frame[f"mc_{kind}"] = unc_mc[regime][name][kind]
            for (r, target, method, grouping), sets in sets_store.items():
                if r == regime and target == name:
                    frame[f"set_{method}_{grouping}"] = encode_sets(sets)
            frame.to_csv(predictions / f"{regime}__{name.replace('@', '_at_')}.csv", index=False)
    (out_dir / "thresholds.json").write_text(json.dumps(
        {"alpha": ALPHA, "temperature": True,
         "thresholds": {f"{r}|{m}|{g}": {str(k): v for k, v in th.items()} for (r, m, g), th in thresholds_store.items()}},
        indent=2), encoding="utf-8")

    # Tables and figure.
    sequences = pd.DataFrame([{"family": f, **row} for f, rows in families.items() for row in rows])
    pd.DataFrame(rows_metrics).to_csv(out_dir / "metrics.csv", index=False)
    pd.DataFrame(rows_auc).to_csv(out_dir / "auc_ci.csv", index=False)
    pd.DataFrame(rows_diff).to_csv(out_dir / "auc_differences.csv", index=False)
    pd.DataFrame(rows_cov).to_csv(out_dir / "coverage.csv", index=False)
    pd.DataFrame(rows_unc).to_csv(out_dir / "uncertainty.csv", index=False)
    pd.DataFrame(rows_sens).to_csv(out_dir / "sensitivity.csv", index=False)
    pd.DataFrame(rows_pose).to_csv(out_dir / "pose_stress.csv", index=False)
    pd.DataFrame(rows_ext).to_csv(out_dir / "external.csv", index=False)
    # Every decision family (fixed sequences for H1 and H3, Holm for H2): which step holds and which does not.
    sequences.to_csv(out_dir / "sequences.csv", index=False)
    lap("tables", mark)
    summary = {"eval": ev_name, "phase4": args.phase4, "n_boot": args.n_boot, "h3_delta": args.h3_delta, "h1_margin": args.h1_margin,
               "temperatures": temperatures, "external": external,
               "runs": {r: [str(p) for p in ps] for r, ps in runs.items()}, "mc_runs": {r: [str(p) for p in ps] for r, ps in mc_runs.items()},
               "epochs": {r: [m["epoch"] for m in ms] for r, ms in inferred.items()}, "degraded_set": degraded, "pose_stress_set": pose_set,
               "h1_power_inputs": h1_inputs,
               "predicted_stratum_counts": {name: {g: int((v == g).sum()) for g in STRATA} for name, v in predicted.items()
                                            if name in ("calib_C", ev_name, external)},
               "n": {name: len(t) for name, t in tables.items()}, "timings_seconds": timings,
               "seconds": round(time.time() - started, 1), "commit": os.environ.get("RETDX_GIT_COMMIT", "unknown")}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_table(out_dir, pd.DataFrame(rows_auc), pd.DataFrame(rows_cov), sequences, ev_name)
    write_figure(out_dir, pd.DataFrame(rows_auc), pd.DataFrame(rows_cov), ev_name)
    print(json.dumps(summary, indent=2))
    from retdx.engine.success import write_success
    from retdx.engine.traceability import get_git_state, get_image_tag

    commit = get_git_state().commit
    for target in filter(None, [out_dir, os.environ.get("RETDX_JOB_OUTPUT")]):
        write_success(target, commit=commit, image=get_image_tag(),
                      config={"argv": sys.argv[1:], "cfg": OmegaConf.to_container(cfg, resolve=True)},
                      manifest_sha256=cfg.data.manifest_sha256,
                      extra={"eval": ev_name, "phase4": args.phase4, "external": external,
                             "degraded_set_sha256": degraded.get("manifest_sha256"),
                             "pose_stress_set_sha256": pose_set.get("manifest_sha256"),
                             "runs": summary["runs"], "mc_runs": summary["mc_runs"]})


def write_table(out_dir: Path, auc: pd.DataFrame, cov: pd.DataFrame, sequences: pd.DataFrame, eval_name: str) -> None:
    """Table 1 skeleton: AUC [95% CI] by stratum and regime; LAC coverage; the steps of every family."""
    lines = [f"Table skeleton ({eval_name}{'; DRESS REHEARSAL, NOT PAPER RESULTS' if eval_name != 'test' else ''})", "",
             "| Regime | All | Good | Usable | Reject | Usable+Reject |", "| --- | --- | --- | --- | --- | --- |"]
    main_auc = auc[(auc["set"] == eval_name) & auc["regime"].isin(["a", "b", "c"])]
    for regime, group in main_auc.groupby("regime"):
        cells = {row.stratum: f"{row.auc:.3f} [{row.low:.3f}, {row.high:.3f}] (n={row.n})" for row in group.itertuples()}
        lines.append(f"| {regime} | " + " | ".join(cells.get(s, "") for s in ("all", "Good", "Usable", "Reject", LOW)) + " |")
    lines += ["", "| Regime | LAC grouping | Coverage Good | Coverage Usable | Coverage Reject | Reject class 1 | Missed referables in Reject |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    sub = cov[(cov["method"] == "lac") & (cov["temperature"]) & (cov["alpha"] == ALPHA) & (cov["set"] == eval_name)]
    for (regime, grouping), group in sub.groupby(["regime", "grouping"]):
        g = group.set_index("subset")
        cells = [f"{g['coverage'].get(k, float('nan')):.3f}" for k in ("group_Good", "group_Usable", "group_Reject", "group_Reject_class_1")]
        cells.append(f"{g['missed_referable_rate'].get('group_Reject', float('nan')):.3f}")
        lines.append(f"| {regime} | {grouping} | " + " | ".join(cells) + " |")
    if len(sequences):
        lines += ["", "| Family | Step | Criterion | 95% CI | Met | Confirmatory | Accepted |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for row in sequences.to_dict("records"):
            met = row.get("met")
            if met is None or met != met:
                met = row.get("met_adjusted")
            confirmatory = row.get("confirmatory")
            confirmatory = "" if confirmatory is None or confirmatory != confirmatory else bool(confirmatory)
            lines.append(f"| {row['family']} | {row['contrast']} | {row['criterion']} | [{row['low_95']:.4f}, {row['high_95']:.4f}] | "
                         f"{bool(met)} | {confirmatory} | {bool(row['accepted'])} |")
    (out_dir / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_figure(out_dir: Path, auc: pd.DataFrame, cov: pd.DataFrame, eval_name: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    strata = ["Good", "Usable", "Reject"]
    auc = auc[(auc["set"] == eval_name) & auc["regime"].isin(["a", "b", "c"])]
    regimes = sorted(auc["regime"].unique())
    for k, regime in enumerate(regimes):
        rows = auc[auc["regime"] == regime].set_index("stratum").reindex(strata)
        x = np.arange(len(strata)) + (k - (len(regimes) - 1) / 2) * 0.2
        left.errorbar(x, rows["auc"], yerr=[rows["auc"] - rows["low"], rows["high"] - rows["auc"]], fmt="o", capsize=3, label=f"({regime})")
    left.set_xticks(range(len(strata)), strata)
    left.set_ylabel("AUC (95% CI)")
    left.set_title("Referable DR by quality stratum")
    left.legend()
    sub = cov[(cov["method"] == "lac") & (cov["temperature"]) & (cov["alpha"] == ALPHA) & (cov["regime"] == PRIMARY_REGIME)
              & (cov["set"] == eval_name) & ~cov["grouping"].str.endswith("_x_class")]
    groupings = list(dict.fromkeys(sub["grouping"]))
    for k, grouping in enumerate(groupings):
        g = sub[sub["grouping"] == grouping].set_index("subset")["coverage"]
        x = np.arange(len(strata)) + (k - (len(groupings) - 1) / 2) * 0.2
        right.plot(x, [g.get(f"group_{s}", np.nan) for s in strata], "o", label=grouping)
    right.axhline(1 - ALPHA, color="grey", linestyle="--", linewidth=1)
    right.set_xticks(range(len(strata)), strata)
    right.set_ylabel("Coverage (LAC, regime c)")
    right.set_title("Conformal coverage by stratum")
    right.legend()
    if eval_name != "test":
        figure.suptitle(f"Dress rehearsal on {eval_name}: not paper results", color="crimson")
    figure.tight_layout()
    figure.savefig(out_dir / "figure_skeleton.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    sys.exit(main())
