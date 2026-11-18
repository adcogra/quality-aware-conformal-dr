"""Figures and tables of the P1 paper from the saved phase-4 outputs (no model, no inference).

Reads only the tables and per-image predictions written by the final evaluation
(its output folder and predictions/) and the frozen manifest.
Nothing is recomputed that would change a reported number: decision intervals come from
sequences.csv; the only new computation is descriptive (means of the uncertainty by stratum
and level, with cluster-bootstrap intervals for the figure).

Output: vector PDF figures at IEEE column width (3.5 in) or double column (7.16 in), fonts of
8-9 pt, and the tables as CSV and Markdown.

  python scripts/make_paper_figures.py --results DIR --predictions DIR --manifest FILE --output DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COLUMN, DOUBLE = 3.5, 7.16
STRATA = ["Good", "Usable", "Reject"]
LOW = "low (Usable+Reject)"
REGIME_LABEL = {"a": "(a) standard", "b": "(b) + retdeg", "c": "(c) + retdeg + quality head"}
REGIME_COLOR = {"a": "#4c72b0", "b": "#dd8452", "c": "#55a868"}
VARIANT_LABEL = {"marginal": "Marginal", "mondrian_eyeq": "Mondrian (EyeQ)", "mondrian_pred": "Mondrian (predicted)",
                 "mondrian_eyeq_x_class": "Mondrian (EyeQ) x class", "mondrian_pred_x_class": "Mondrian (predicted) x class"}
VARIANT_COLOR = {"marginal": "#8c8c8c", "mondrian_eyeq": "#4c72b0", "mondrian_pred": "#55a868",
                 "mondrian_eyeq_x_class": "#8172b3", "mondrian_pred_x_class": "#c44e52"}
ALPHA, DELTA = 0.10, 0.03


def style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 7, "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "lines.linewidth": 1.0, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def offsets(n: int, width: float = 0.24) -> np.ndarray:
    return (np.arange(n) - (n - 1) / 2) * width


def cluster_mean_ci(values: np.ndarray, clusters: np.ndarray, n_boot: int = 1000, seed: int = 20261112) -> tuple[float, float]:
    """95% percentile interval of the mean, resampling clusters (descriptive, for the figure only)."""
    codes, inverse = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(codes))
    counts = np.bincount(inverse, minlength=len(codes)).astype(float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(codes), size=(n_boot, len(codes)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def figure_auc(auc: pd.DataFrame, out: Path) -> None:
    """Fig. 2: AUC by quality stratum and regime (H1), internal test."""
    import matplotlib.pyplot as plt

    groups = ["Good", "Usable", "Reject", LOW]
    names = ["Good", "Usable", "Reject", "Usable ∪\nReject"]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.2))
    for k, regime in enumerate("abc"):
        rows = auc[(auc["set"] == "test") & (auc["regime"] == regime)].set_index("stratum").reindex(groups)
        x = np.arange(len(groups)) + offsets(3)[k]
        ax.errorbar(x, rows["auc"], yerr=[rows["auc"] - rows["low"], rows["high"] - rows["auc"]], fmt="o", ms=3, capsize=2,
                    elinewidth=0.8, color=REGIME_COLOR[regime], label=REGIME_LABEL[regime])
    ax.axvline(2.5, color="0.8", linewidth=0.6)
    ax.set_xticks(range(len(groups)), names)
    ax.set_ylabel("AUC (95% CI)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.5, handletextpad=0.3, columnspacing=0.8)
    fig.savefig(out / "fig2_auc_by_stratum.pdf")
    plt.close(fig)


def figure_coverage(cov: pd.DataFrame, seq: pd.DataFrame, out: Path) -> None:
    """Fig. 3: LAC coverage of regime (c) by stratum and variant (H3), with the 0.90 target and the delta band."""
    import matplotlib.pyplot as plt

    variants = ["marginal", "mondrian_eyeq", "mondrian_pred"]
    sub = cov[(cov["set"] == "test") & (cov["regime"] == "c") & (cov["method"] == "lac") & (cov["temperature"]) & (cov["alpha"] == ALPHA)]
    family = seq[seq["family"] == "H3 LAC, primary (conditional on calib_C; regime c, primary regime)"].set_index("contrast")
    steps = {"marginal": "H3a marginal", "mondrian_eyeq": "H3b mondrian_eyeq", "mondrian_pred": "H3c mondrian_pred"}
    fig, ax = plt.subplots(figsize=(COLUMN, 2.2))
    ax.axhspan(1 - ALPHA - DELTA, 1 - ALPHA, color="0.92", zorder=0, label=f"Non-inferiority band (δ = {DELTA})")
    ax.axhline(1 - ALPHA, color="0.4", linestyle="--", linewidth=0.7, label="Target 0.90")
    for k, variant in enumerate(variants):
        rows = sub[sub["grouping"] == variant].set_index("subset")
        y = [rows["coverage"].get(f"group_{s}", np.nan) for s in STRATA]
        x = np.arange(len(STRATA)) + offsets(3)[k]
        ax.plot(x, y, "o", ms=3.5, color=VARIANT_COLOR[variant], label=VARIANT_LABEL[variant], zorder=3)
        step = family.loc[steps[variant]]  # decision interval, Reject only
        ax.errorbar(x[2], y[2], yerr=[[y[2] - step["low_95"]], [step["high_95"] - y[2]]], fmt="none", capsize=2, elinewidth=0.8,
                    color=VARIANT_COLOR[variant], zorder=3)
    ax.set_xticks(range(len(STRATA)), STRATA)
    ax.set_ylabel("Coverage, LAC, regime (c)")
    ax.set_ylim(0.78, 0.95)
    ax.legend(frameon=False, loc="lower left", ncol=1)
    fig.savefig(out / "fig3_coverage_by_stratum.pdf")
    plt.close(fig)


def figure_missed(cov: pd.DataFrame, out: Path) -> None:
    """Fig. 4 (exploratory): share of referable images whose set is {not referable}, by stratum and variant."""
    import matplotlib.pyplot as plt

    variants = ["marginal", "mondrian_eyeq", "mondrian_pred", "mondrian_eyeq_x_class", "mondrian_pred_x_class"]
    sub = cov[(cov["set"] == "test") & (cov["regime"] == "c") & (cov["method"] == "lac") & (cov["temperature"]) & (cov["alpha"] == ALPHA)]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.3))
    width = 0.15
    for k, variant in enumerate(variants):
        rows = sub[sub["grouping"] == variant].set_index("subset")
        y = [rows["missed_referable_rate"].get(f"group_{s}", np.nan) for s in STRATA]
        ax.bar(np.arange(len(STRATA)) + offsets(len(variants), width)[k], y, width=width, color=VARIANT_COLOR[variant],
               label=VARIANT_LABEL[variant])
    ax.set_xticks(range(len(STRATA)), STRATA)
    ax.set_ylabel("Missed referables\n(set = {not referable})")
    ax.set_title("Exploratory (added after the dress rehearsal on val)", fontsize=7, loc="left")
    ax.set_ylim(0, 0.42)
    ax.legend(frameon=False, loc="upper left", fontsize=6.5, ncol=2, columnspacing=0.8)
    fig.savefig(out / "fig4_missed_referables.pdf")
    plt.close(fig)


def figure_uncertainty(predictions: Path, out: Path) -> pd.DataFrame:
    """Fig. 5: mean epistemic and aleatoric uncertainty of regime (c) by EyeQ stratum and synthetic level."""
    import matplotlib.pyplot as plt

    test = pd.read_csv(predictions / "c__test.csv")
    rows = []
    for stratum in STRATA:
        part = test[test["eyeq"] == stratum]
        for kind in ("epistemic", "aleatoric"):
            low, high = cluster_mean_ci(part[kind].to_numpy(), part["cluster"].astype(str).to_numpy())
            rows.append({"axis": "EyeQ stratum", "group": stratum, "kind": kind, "mean": part[kind].mean(), "low": low, "high": high,
                         "n": len(part)})
    for level in ("none", "mild", "moderate", "severe"):
        part = pd.read_csv(predictions / f"c__test_good_at_{level}.csv")
        for kind in ("epistemic", "aleatoric"):
            low, high = cluster_mean_ci(part[kind].to_numpy(), part["cluster"].astype(str).to_numpy())
            rows.append({"axis": "synthetic level", "group": level, "kind": kind, "mean": part[kind].mean(), "low": low, "high": high,
                         "n": len(part)})
    table = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE * 0.62, 3.0), sharex="col")
    panels = (("EyeQ stratum", STRATA, STRATA, "Real quality (test)"),
              ("synthetic level", ["none", "mild", "moderate", "severe"], ["None", "Mild", "Mod.", "Severe"],
               "retdeg level (Good test images)"))
    for column, (axis, groups, labels, title) in enumerate(panels):
        for row, (kind, marker, color) in enumerate((("epistemic", "o", "#4c72b0"), ("aleatoric", "s", "#dd8452"))):
            ax = axes[row, column]
            part = table[(table["axis"] == axis) & (table["kind"] == kind)].set_index("group").reindex(groups)
            x = np.arange(len(groups))
            ax.errorbar(x, part["mean"], yerr=[part["mean"] - part["low"], part["high"] - part["mean"]], fmt=marker + "-", ms=3,
                        capsize=2, elinewidth=0.8, color=color)
            ax.set_xticks(range(len(groups)), labels)
            if row == 0:
                ax.set_title(title)
            if column == 0:
                ax.set_ylabel(f"{kind.capitalize()} (nats)")
    fig.tight_layout()
    fig.savefig(out / "fig5_uncertainty.pdf")
    plt.close(fig)
    return table


def table_data(manifest: Path) -> pd.DataFrame:
    """Table 1: images, patients and referable share by partition and EyeQ stratum (reserved_p4 is not used in P1)."""
    m = pd.read_csv(manifest, dtype={"quality": "string", "partition": "string"})
    m = m[m["partition"] != "reserved_p4"]
    m["stratum"] = m["quality"].fillna("no EyeQ")
    rows = []
    for partition in ["train", "val", "calib_T", "calib_C", "test"]:
        part = m[m["partition"] == partition]
        row = {"partition": partition, "images": len(part), "patients": part["patient"].nunique(),
               "referable_share": round(float(part["referable"].mean()), 4)}
        for stratum in [*STRATA, "no EyeQ"]:
            s = part[part["stratum"] == stratum]
            row[f"{stratum}_images"] = len(s)
            row[f"{stratum}_referable"] = int(s["referable"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def table_sequences(seq: pd.DataFrame) -> pd.DataFrame:
    """Table 2: every step of the primary families, as decided (fixed sequences and Holm)."""
    primary = ["H1 (fixed sequence)", "H3 LAC, primary (conditional on calib_C; regime c, primary regime)", "H2 (regime c, primary)"]
    out = seq[seq["family"].isin(primary)].copy()
    out["met"] = out["met"].where(out["met"].notna(), out.get("met_adjusted"))
    keep = ["family", "contrast", "criterion", "low_95", "high_95", "adjusted_level", "low_adjusted", "high_adjusted", "met",
            "confirmatory", "accepted"]
    return out[[c for c in keep if c in out.columns]]


def to_markdown(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(map(str, frame.columns)) + " |\n| " + " | ".join("---" for _ in frame.columns) + " |\n"
    body = "".join("| " + " | ".join("" if pd.isna(v) else (f"{v:.4f}" if isinstance(v, float) else str(v)) for v in row) + " |\n"
                   for row in frame.itertuples(index=False))
    return header + body


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    style()
    auc = pd.read_csv(args.results / "auc_ci.csv")
    cov = pd.read_csv(args.results / "coverage.csv")
    seq = pd.read_csv(args.results / "sequences.csv")
    figure_auc(auc, args.output)
    figure_coverage(cov, seq, args.output)
    figure_missed(cov, args.output)
    unc = figure_uncertainty(args.predictions, args.output)

    tables = {"table1_data": table_data(args.manifest), "table2_sequences": table_sequences(seq), "fig5_uncertainty_values": unc}
    # Supplementary extracts (no new statistics): Messidor-2, APS, no temperature, alpha 0.05, sensitivity, all families.
    lac_c = cov[(cov["regime"] == "c") & (cov["subset"].isin(["all", "group_Good", "group_Usable", "group_Reject", "group_Reject_class_1"]))]
    tables["supp_messidor2_auc_coverage"] = pd.read_csv(args.results / "external.csv")
    tables["supp_aps_coverage"] = lac_c[(lac_c["method"] == "aps") & (lac_c["temperature"]) & (lac_c["alpha"] == ALPHA) & (lac_c["set"] == "test")]
    tables["supp_no_temperature"] = lac_c[(lac_c["method"] == "lac") & (~lac_c["temperature"]) & (lac_c["alpha"] == ALPHA) & (lac_c["set"] == "test")]
    tables["supp_alpha_005"] = lac_c[(lac_c["method"] == "lac") & (lac_c["temperature"]) & (lac_c["alpha"] == 0.05) & (lac_c["set"] == "test")]
    tables["supp_sensitivity"] = pd.read_csv(args.results / "sensitivity.csv")
    tables["supp_all_families"] = seq
    tables["supp_auc_differences"] = pd.read_csv(args.results / "auc_differences.csv")
    tables["supp_pose_stress"] = pd.read_csv(args.results / "pose_stress.csv")
    for name, frame in tables.items():
        frame.to_csv(args.output / f"{name}.csv", index=False)
        (args.output / f"{name}.md").write_text(to_markdown(frame), encoding="utf-8")
    print("written:", sorted(p.name for p in args.output.iterdir()))


if __name__ == "__main__":
    main()
