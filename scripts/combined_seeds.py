#!/usr/bin/env python
"""Extension A: intervals that combine the three seed ensembles (secondary).

Added after the test set was opened; secondary. As planned in the study protocol, the main interval
averages the three seeds within each resample: in every patient resample of
test (the same one for the three ensembles), the statistic is the mean over the three ensembles.
- H1: the four AUC differences of the fixed sequence (b-a and c-a, Usable+Reject and Good).
- H3: LAC coverage in EyeQ Reject, conditional on calib_C (the primary estimand), marginal,
  Mondrian-EyeQ and Mondrian-predicted, for each regime; the fixed sequence H3a -> H3b -> H3c.
Nothing is fitted: it reads the saved per-image predictions (p_temperature, label, eyeq,
predicted_stratum, cluster) and each ensemble's thresholds.json, and uses the frozen functions
(roc_auc, predict_sets, make_resamples, interval, fixed_sequence). Resamples: make_resamples on the
test clusters with the evaluation seed (20261111), i.e. exactly those of evaluate.py, so each
ensemble alone must reproduce its own intervals; both checks are written to the output.

    python scripts/combined_seeds.py --run core=DIR --run s2=DIR --run s3=DIR --output DIR
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from retdx.eval.bootstrap import fixed_sequence, interval, make_resamples
from retdx.eval.conformal import predict_sets
from retdx.metrics.classification import roc_auc

ALPHA, H1_MARGIN, H3_DELTA, SEED, N_BOOT = 0.10, 0.01, 0.03, 20261111, 2000
LOW = "low (Usable+Reject)"
H1_STEPS = [("b-a", LOW, "lower_gt", 0.0), ("b-a", "Good", "lower_gt", -H1_MARGIN),
            ("c-a", LOW, "lower_gt", 0.0), ("c-a", "Good", "lower_gt", -H1_MARGIN)]
H3_STEPS = [("H3a marginal", "marginal", "upper_lt", 1 - ALPHA), ("H3b mondrian_eyeq", "mondrian_eyeq", "lower_ge", 1 - ALPHA - H3_DELTA),
            ("H3c mondrian_pred", "mondrian_pred", "lower_ge", 1 - ALPHA - H3_DELTA)]
TOL_POINT, TOL_CI = 1e-9, 1e-9


def load(path: Path) -> dict:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {"image": np.array([r["image"] for r in rows], dtype=object), "y": np.array([int(r["label"]) for r in rows]),
            "p": np.array([float(r["p_temperature"]) for r in rows]),
            "eyeq": np.array([r["eyeq"] or None for r in rows], dtype=object),
            "pred": np.array([r["predicted_stratum"] or None for r in rows], dtype=object),
            "cluster": np.array([r["cluster"] for r in rows], dtype=object)}


def stratum_mask(eyeq: np.ndarray, stratum: str) -> np.ndarray:
    return np.isin(eyeq, ["Usable", "Reject"]) if stratum == LOW else eyeq == stratum


def table(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="append", required=True, help="NAME=EVALUATION_OUTPUT_DIR")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = {k: Path(v) for k, v in (item.split("=", 1) for item in args.run)}
    pred = {n: {r: load(d / "predictions" / f"{r}__test.csv") for r in "abc"} for n, d in runs.items()}
    thr = {n: json.loads((d / "thresholds.json").read_text())["thresholds"] for n, d in runs.items()}

    # Same images, order, labels, strata and clusters in every ensemble and regime.
    ref = pred[next(iter(runs))]["a"]
    for n in runs:
        for r in "abc":
            for key in ("image", "y", "eyeq", "cluster"):
                if not np.array_equal(pred[n][r][key], ref[key]):
                    raise SystemExit(f"{n}/{r}: column {key} differs from the reference")
    y, eyeq = ref["y"], ref["eyeq"]
    resamples = make_resamples(ref["cluster"], N_BOOT, SEED)
    checks, out_rows = [], []

    def record(kind, name, combined_point, per_ens_points, samples_by_ens, step):
        mean_points = float(np.mean(per_ens_points))
        checks.append({"check": f"{kind} {name}: point = mean of the three tables", "value": combined_point,
                       "expected": mean_points, "abs_diff": abs(combined_point - mean_points),
                       "ok": abs(combined_point - mean_points) <= TOL_POINT})
        return step

    # H1: per-ensemble AUC per regime and stratum, on the shared resamples.
    auc_tables = {n: {(r["contrast"], r["stratum"]): r for r in table(d / "auc_differences.csv") if r["set"] == "test"}
                  for n, d in runs.items()}
    auc_ci = {n: {(r["regime"], r["stratum"]): r for r in table(d / "auc_ci.csv") if r["set"] == "test"} for n, d in runs.items()}
    h1_steps = []
    for contrast, stratum, kind, bound in H1_STEPS:
        other = contrast[0]
        mask = stratum_mask(eyeq, stratum)
        diffs = {}
        for n in runs:
            pa, po = pred[n]["a"]["p"], pred[n][other]["p"]
            diffs[n] = np.array([roc_auc(y[i][mask[i]], po[i][mask[i]]) - roc_auc(y[i][mask[i]], pa[i][mask[i]]) for i in resamples])
            point = roc_auc(y[mask], po[mask]) - roc_auc(y[mask], pa[mask])
            want = float(auc_tables[n][(contrast, stratum)]["difference"])
            checks.append({"check": f"H1 {contrast} {stratum} [{n}]: point vs its table", "value": point, "expected": want,
                           "abs_diff": abs(point - want), "ok": abs(point - want) <= 1e-9})
            lo, hi = interval(diffs[n])
            for side, v in (("low", lo), ("high", hi)):
                w = float(auc_tables[n][(contrast, stratum)][side])
                checks.append({"check": f"H1 {contrast} {stratum} [{n}]: {side} vs its table", "value": v, "expected": w,
                               "abs_diff": abs(v - w), "ok": abs(v - w) <= TOL_CI})
        combined = np.mean([diffs[n] for n in runs], axis=0)
        point = float(np.mean([roc_auc(y[mask], pred[n][other]["p"][mask]) - roc_auc(y[mask], pred[n]["a"]["p"][mask]) for n in runs]))
        record("H1", f"{contrast} {stratum}", point, [float(auc_tables[n][(contrast, stratum)]["difference"]) for n in runs], None, None)
        name = f"{contrast} {stratum} ({'gain' if bound == 0 else 'non-inferiority'})"
        h1_steps.append((name, combined, kind, bound))
        out_rows.append({"family": "H1 (fixed sequence), mean of 3 ensembles", "contrast": name, "estimate": point,
                         **{f"{n}_estimate": float(auc_tables[n][(contrast, stratum)]["difference"]) for n in runs}})
    families = {"H1 (fixed sequence), mean of 3 ensembles": fixed_sequence(h1_steps)}

    # H3: covered per image with each ensemble's own calib_C thresholds (calibration fixed).
    cov_tables = {n: {(r["regime"], r["grouping"]): r for r in table(d / "coverage.csv")
                      if r["set"] == "test" and r["temperature"] == "True" and r["alpha"] == "0.1" and r["method"] == "lac"
                      and r["subset"] == "group_Reject"} for n, d in runs.items()}
    reject = eyeq == "Reject"
    for regime in "abc":
        steps = []
        for name, grouping, kind, bound in H3_STEPS:
            samples, points = {}, {}
            for n in runs:
                t = thr[n][f"{regime}|lac|{grouping}"]
                groups = None if grouping == "marginal" else (eyeq if grouping == "mondrian_eyeq" else pred[n]["c"]["pred"])
                sets = predict_sets("lac", pred[n][regime]["p"], t, groups)
                covered = sets[np.arange(len(y)), y]
                samples[n] = np.array([covered[i[reject[i]]].mean() if reject[i].any() else np.nan for i in resamples])
                points[n] = float(covered[reject].mean())
                want = float(cov_tables[n][(regime, grouping)]["coverage"])
                checks.append({"check": f"H3 {regime} {grouping} [{n}]: coverage vs its table", "value": points[n], "expected": want,
                               "abs_diff": abs(points[n] - want), "ok": abs(points[n] - want) <= 1e-9})
            combined = np.mean([samples[n] for n in runs], axis=0)
            point = float(np.mean(list(points.values())))
            record("H3", f"{regime} {grouping}", point, [float(cov_tables[n][(regime, grouping)]["coverage"]) for n in runs], None, None)
            steps.append((name, combined, kind, bound))
            out_rows.append({"family": f"H3 LAC, conditional on calib_C, regime {regime}, mean of 3 ensembles", "contrast": name,
                             "estimate": point, **{f"{n}_estimate": points[n] for n in runs}})
        families[f"H3 LAC, conditional on calib_C, regime {regime}, mean of 3 ensembles"] = fixed_sequence(steps)

    # Per-ensemble H3 intervals must match each ensemble's sequences.csv.
    for n, d in runs.items():
        for r in table(d / "sequences.csv"):
            fam = r["family"]
            if fam.startswith("H3 LAC, primary (conditional on calib_C; regime "):
                regime = fam.split("regime ")[1][0]
                grouping = r["contrast"].split()[1]
                t = thr[n][f"{regime}|lac|{grouping}"]
                groups = None if grouping == "marginal" else (eyeq if grouping == "mondrian_eyeq" else pred[n]["c"]["pred"])
                covered = predict_sets("lac", pred[n][regime]["p"], t, groups)[np.arange(len(y)), y]
                lo, hi = interval(np.array([covered[i[reject[i]]].mean() for i in resamples]))
                for side, v in (("low_95", lo), ("high_95", hi)):
                    checks.append({"check": f"H3 {regime} {grouping} [{n}]: {side} vs its sequences.csv", "value": v,
                                   "expected": float(r[side]), "abs_diff": abs(v - float(r[side])), "ok": abs(v - float(r[side])) <= TOL_CI})

    seq_rows = [{"family": fam, **row} for fam, rows in families.items() for row in rows]
    est = {(r["family"], r["contrast"]): r for r in out_rows}
    for row in seq_rows:
        row.update({k: v for k, v in est[(row["family"], row["contrast"])].items() if k not in ("family", "contrast")})
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "combined_sequences.csv", seq_rows)
    write(args.output / "combined_checks.csv", checks)
    n_bad = sum(not c["ok"] for c in checks)
    summary = {"runs": {n: str(d) for n, d in runs.items()}, "n_boot": N_BOOT, "seed": SEED, "n_checks": len(checks),
               "n_checks_failed": n_bad, "max_abs_diff": max(c["abs_diff"] for c in checks)}
    (args.output / "combined_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if n_bad:
        raise SystemExit(f"{n_bad} checks failed: see combined_checks.csv (no _SUCCESS)")
    (args.output / "_SUCCESS").write_text(json.dumps(summary) + "\n")
    print(f"done output={args.output} checks={len(checks)} max_abs_diff={summary['max_abs_diff']:.2e}")


def write(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
