"""Power analysis for H3 and the H1 non-inferiority.

Design (pre-registered, preregistration/analysis_plan_P1.md, section 3.1):

- **Estimand: coverage conditional on the calibration.** The deployed system is ONE predictor
  calibrated on calib_C; the interval is a patient bootstrap over test only, with the
  calibration fixed. The simulation still draws calib_C anew in every replicate, so the true
  conditional coverage fluctuates around 1 - alpha as it would in the study.
- **Fixed sequence instead of Holm:** H3a (marginal under-covers in Reject: upper limit of the
  95 % interval < 0.90) -> H3b (Mondrian-EyeQ: lower limit >= 0.90 - delta) -> H3c (Mondrian
  with the predicted stratum: same criterion). Each step with the unadjusted 95 % interval,
  and only if the previous one passed. H1: (b) - (a) in Reject > 0 -> (b) - (a) in Good >
  -Delta -> the same for (c); the non-inferiority step is simulated here.

Only sizes and the patient structure of the frozen partitions are used (EyeQ stratum,
patient and, for H1, the share of referable images in Good), never a model output on test.

LAC scores are exchangeable within a Mondrian group, so with uniform scores (Gaussian copula,
correlation `rho_eye` between the two eyes of a patient) the conformal threshold is itself
the true conditional coverage. For H3a the marginal threshold comes from all of calib_C and
sits, on the Reject score scale, at the true marginal coverage in Reject (0.85 or 0.87).

H1: binormal scores of two fixed models with the same true AUC, within-class correlation
`score_corr` (estimated on val in the dress rehearsal), and correlation `rho_eye` between eyes.

numpy and scipy only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import norm

ALPHA = 0.10
LEVEL = 0.95


def read_manifest(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return [{"patient": r["patient"], "partition": r["partition"], "quality": r["quality"], "referable": r["referable"]}
                for r in csv.DictReader(handle)]


def cluster_sizes(rows: list[dict], partition: str, quality: str | None) -> np.ndarray:
    """Images per patient in a partition (and stratum): the units the bootstrap resamples."""
    counts = Counter(r["patient"] for r in rows if r["partition"] == partition and (quality is None or r["quality"] == quality))
    return np.array(sorted(counts.values()), dtype=int)


def scaled_sizes(sizes: np.ndarray, images: int, rng) -> np.ndarray:
    """Cluster sizes with about `images` images, drawn from the real cluster structure."""
    out = list(rng.permutation(sizes))
    while sum(out) < images:
        out.append(int(rng.choice(sizes)))
    while sum(out) > images and len(out) > 1:
        out.pop()
    return np.array(out, dtype=int)


def clustered_uniform(sizes: np.ndarray, rho: float, rng) -> tuple[np.ndarray, np.ndarray]:
    patient = np.repeat(np.arange(len(sizes)), sizes)
    z = math.sqrt(rho) * rng.standard_normal(len(sizes))[patient] + math.sqrt(1 - rho) * rng.standard_normal(len(patient))
    return norm.cdf(z), patient


def conformal_threshold(scores: np.ndarray) -> float:
    n = len(scores)
    rank = math.ceil((n + 1) * (1 - ALPHA))
    return float(np.sort(scores)[rank - 1]) if rank <= n else math.inf


def boot_weights(patient: np.ndarray, n_boot: int, rng) -> np.ndarray:
    n = patient.max() + 1
    return rng.multinomial(n, np.full(n, 1 / n), size=n_boot)[:, patient]


def interval(values: np.ndarray) -> tuple[float, float]:
    tail = (1 - LEVEL) / 2
    return float(np.quantile(values, tail)), float(np.quantile(values, 1 - tail))


def simulate_h3(sizes: dict, rho: float, pred_images: int, true_marginal: float, deltas, n_sim: int, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    pred_sizes = scaled_sizes(sizes["calib_C_Reject"], pred_images, rng)
    passed = {"H3a": 0, **{f"H3b delta={d}": 0 for d in deltas}, **{f"H3c delta={d}": 0 for d in deltas},
              **{f"H3b alone delta={d}": 0 for d in deltas}}
    true_cond, half_widths = [], []
    for _ in range(n_sim):
        test, tp = clustered_uniform(sizes["test_Reject"], rho, rng)
        q_eyeq = conformal_threshold(clustered_uniform(sizes["calib_C_Reject"], rho, rng)[0])
        q_pred = conformal_threshold(clustered_uniform(pred_sizes, rho, rng)[0])
        q_all = conformal_threshold(clustered_uniform(sizes["calib_C_all"], rho, rng)[0])
        q_marg = q_all * true_marginal / (1 - ALPHA)  # on the Reject scale: P(score <= q_marg) ~ true_marginal
        true_cond.append(q_eyeq)
        w = boot_weights(tp, n_boot, rng)
        total = w.sum(axis=1)
        cov = {name: (w @ (test <= q).astype(float)) / total for name, q in (("marg", q_marg), ("eyeq", q_eyeq), ("pred", q_pred))}
        ok_a = interval(cov["marg"])[1] < 1 - ALPHA
        low_eyeq, high_eyeq = interval(cov["eyeq"])
        low_pred = interval(cov["pred"])[0]
        half_widths.append((high_eyeq - low_eyeq) / 2)
        passed["H3a"] += ok_a
        for d in deltas:
            ok_b = low_eyeq >= 1 - ALPHA - d
            passed[f"H3b alone delta={d}"] += ok_b
            passed[f"H3b delta={d}"] += ok_a and ok_b
            passed[f"H3c delta={d}"] += ok_a and ok_b and low_pred >= 1 - ALPHA - d
    return {"power": {k: v / n_sim for k, v in passed.items()}, "true_conditional_coverage_sd": float(np.std(true_cond)),
            "true_conditional_coverage_mean": float(np.mean(true_cond)), "mean_half_width_95": float(np.mean(half_widths)),
            "pred_calib_images": int(pred_sizes.sum())}


def weighted_auc(scores, labels, weights) -> np.ndarray:
    order = np.argsort(scores)
    pos = labels[order] == 1
    w = weights[:, order]
    neg_cum = np.cumsum(w * ~pos, axis=1)
    return (w * pos * neg_cum).sum(axis=1) / ((w * pos).sum(axis=1) * (w * ~pos).sum(axis=1))


def simulate_h1(sizes, share, auc, score_corr, rho_eye, margins, n_sim, n_boot, seed) -> dict:
    rng = np.random.default_rng(seed)
    d = math.sqrt(2) * norm.ppf(auc)  # binormal, equal variances: AUC = Phi(d / sqrt(2))
    hits, half = {m: 0 for m in margins}, []
    patient = np.repeat(np.arange(len(sizes)), sizes)

    def pair(n):
        x, y = rng.standard_normal(n), rng.standard_normal(n)
        return x, score_corr * x + math.sqrt(1 - score_corr**2) * y

    for _ in range(n_sim):
        labels = (rng.random(len(patient)) < share).astype(int)
        ua, ub = pair(len(sizes))
        va, vb = pair(len(patient))
        a = d * labels + math.sqrt(rho_eye) * ua[patient] + math.sqrt(1 - rho_eye) * va
        b = d * labels + math.sqrt(rho_eye) * ub[patient] + math.sqrt(1 - rho_eye) * vb
        w = boot_weights(patient, n_boot, rng)
        low, high = interval(weighted_auc(b, labels, w) - weighted_auc(a, labels, w))
        half.append((high - low) / 2)
        for m in margins:
            hits[m] += low > -m
    return {"power": {f"Delta={m}": hits[m] / n_sim for m in margins}, "mean_half_width_95": float(np.mean(half))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-sim", type=int, default=2000)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--rho-eye", type=float, nargs="+", default=[0.0, 0.5])
    parser.add_argument("--deltas", type=float, nargs="+", default=[0.015, 0.02, 0.025, 0.03])
    parser.add_argument("--pred-calib-images", type=int, nargs="*", default=None,
                        help="Images of calib_C in the predicted Reject stratum (default: 0.75, 1 and 1.25 x EyeQ Reject)")
    parser.add_argument("--h1-auc", type=float, nargs="+", default=[0.93, 0.96])
    parser.add_argument("--h1-corr", type=float, nargs="+", default=[0.7, 0.8, 0.9],
                        help="Within-class correlation of the two models' scores (estimated on val)")
    parser.add_argument("--h1-margins", type=float, nargs="+", default=[0.01, 0.015, 0.02])
    parser.add_argument("--h1-n-sim", type=int, default=300)
    parser.add_argument("--only", choices=["h1", "h3"], default=None)
    parser.add_argument("--seed", type=int, default=20261111)
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    sizes = {"calib_C_Reject": cluster_sizes(rows, "calib_C", "Reject"), "test_Reject": cluster_sizes(rows, "test", "Reject"),
             "calib_C_all": cluster_sizes(rows, "calib_C", None), "test_Good": cluster_sizes(rows, "test", "Good")}
    good = [r for r in rows if r["partition"] == "test" and r["quality"] == "Good"]
    share = sum(r["referable"] == "1" for r in good) / len(good)
    report = {"design": "conditional on calibration, fixed sequence, unadjusted 95% intervals", "seed": args.seed,
              "n_sim": args.n_sim, "n_boot": args.n_boot, "h1_n_sim": args.h1_n_sim,
              "sizes": {k: {"images": int(v.sum()), "patients": int(len(v)), "two_eyes": int((v == 2).sum())} for k, v in sizes.items()},
              "test_Good_referable_share": round(share, 4), "h3": {}, "h1": {}}
    n_reject = int(sizes["calib_C_Reject"].sum())
    preds = args.pred_calib_images or [round(n_reject * f) for f in (0.75, 1.0, 1.25)]
    if args.only != "h1":
        for rho in args.rho_eye:
            for true_marginal in (0.85, 0.87):
                for pred in preds:
                    key = f"rho_eye={rho} true_marginal={true_marginal} pred_calib={pred}"
                    report["h3"][key] = simulate_h3(sizes, rho, pred, true_marginal, args.deltas, args.n_sim, args.n_boot, args.seed)
    if args.only != "h3":
        for auc in args.h1_auc:
            for corr in args.h1_corr:
                report["h1"][f"auc={auc} score_corr={corr} rho_eye=0.5"] = simulate_h1(
                    sizes["test_Good"], share, auc, corr, 0.5, args.h1_margins, args.h1_n_sim, args.n_boot, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
