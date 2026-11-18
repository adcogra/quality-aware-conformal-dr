"""Figures 2 and 3 of the paper, from the aggregated results in results/.

Figure 2: (a) LAC coverage by EyeQ stratum for marginal and Mondrian conformal prediction (H3),
(b) class-conditional coverage by predicted stratum on EyePACS, (c) class-conditional coverage
across datasets. Figure 3: (a, b) relative mean epistemic and aleatoric uncertainty against real
quality and synthetic degradation (H2), (c) referable images that all five members call
non-referable, by retdeg level.

    python paper/fig2_fig3.py [--results results] [--output paper/figures]
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLOURS = {"marg": "#7f7f7f", "eyeq": "#1f5fa8", "pred": "#2e9e5b", "xcls": "#c0392b"}
STRATA = ["Good", "Usable", "Reject"]


def figure2(results: Path, out: Path) -> None:
    C = COLOURS
    cov = pd.read_csv(results / "test_evaluation" / "coverage.csv")
    q = cov[(cov.regime == "c") & (cov.set == "test") & (cov.temperature) & (cov.alpha == 0.1) & (cov.method == "lac")]
    seq = pd.read_csv(results / "test_evaluation" / "sequences.csv")
    s = seq[seq.family.str.startswith("H3 LAC, primary (conditional") & seq.family.str.contains("regime c, primary")]
    ci = {"marginal": s[s.contrast == "H3a marginal"], "mondrian_eyeq": s[s.contrast == "H3b mondrian_eyeq"],
          "mondrian_pred": s[s.contrast == "H3c mondrian_pred"]}
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.05), gridspec_kw=dict(width_ratios=[1.05, 1.05, 1.25]))

    # (a) coverage by EyeQ stratum
    ax = axs[0]
    off = {"marginal": -0.2, "mondrian_eyeq": 0, "mondrian_pred": 0.2}
    lab = {"marginal": "Marginal", "mondrian_eyeq": "Mondrian (EyeQ stratum)", "mondrian_pred": "Mondrian (predicted stratum)"}
    col = {"marginal": C["marg"], "mondrian_eyeq": C["eyeq"], "mondrian_pred": C["pred"]}
    ax.axhspan(0.87, 0.90, color="#e8e8e8", lw=0, zorder=0, label=r"Non-inferiority band ($\delta=0.03$)")
    ax.axhline(0.90, ls="--", lw=0.6, color="k", zorder=1)
    for g in off:
        for i, st in enumerate(STRATA):
            v = q[(q.grouping == g) & (q.subset == "group_" + st)].coverage.iloc[0]
            kw = dict(color=col[g], ms=3.5, marker="o", ls="none", zorder=3)
            if st == "Reject":
                lo, hi = ci[g].low_95.iloc[0], ci[g].high_95.iloc[0]
                ax.errorbar(i + off[g], v, yerr=[[v - lo], [hi - v]], capsize=1.8, elinewidth=0.7, **kw, label=lab[g])
            else:
                ax.plot(i + off[g], v, **kw)
    ax.set_xticks(range(3))
    ax.set_xticklabels(STRATA)
    ax.set_xlabel("EyeQ quality stratum (test)")
    ax.set_ylabel("Coverage (LAC)")
    ax.set_ylim(0.79, 0.95)
    ax.legend(loc="lower left", fontsize=5.6, handletextpad=0.3, borderaxespad=0.2)
    ax.set_title("(a) Coverage by image quality (H3)", fontsize=7.2, loc="left")

    # (b) coverage by class and predicted stratum, EyePACS test
    cc = pd.read_csv(results / "test_evaluation" / "coverage_by_class_345609d.csv")
    e = cc[cc.dataset == "eyepacs_test"]
    ax = axs[1]
    for j, (var, c_, lab_) in enumerate([("mondrian_pred", C["pred"], "Mondrian (predicted stratum)"),
                                         ("mondrian_pred_x_class", C["xcls"], "Mondrian (predicted stratum $\\times$ class)")]):
        for cls, m, fill in [("referable", "o", True), ("non_referable", "s", False)]:
            y = [e[(e.variant == var) & (e.predicted_stratum == st) & (e["class"] == cls)].coverage.iloc[0] for st in STRATA]
            x = np.arange(3) + (-0.17 if j == 0 else 0.17)
            suffix = " $\\times$ class" if "x_class" in var else ""
            name = "referable" if cls == "referable" else "non-referable"
            ax.plot(x, y, marker=m, ls="none", ms=3.5, color=c_, mfc=c_ if fill else "white", mew=0.8,
                    label=f"{lab_.split(' (')[0] + suffix}: {name}")
    ax.axhline(0.90, ls="--", lw=0.6, color="k")
    ax.set_xticks(range(3))
    ax.set_xticklabels(STRATA)
    ax.set_xlabel("Predicted quality stratum (test)")
    ax.set_ylabel("Class-conditional coverage")
    ax.set_ylim(0.6, 1.0)
    ax.legend(loc="lower right", fontsize=5.4, handletextpad=0.2, borderaxespad=0.2)
    ax.set_title("(b) Coverage by class, EyePACS", fontsize=7.2, loc="left")

    # (c) coverage by class across datasets
    ax = axs[2]
    h = pd.read_csv(results / "h4" / "h4_sets.csv")
    hl = pd.read_csv(results / "h4" / "h4_local_sets.csv")

    def get_cc(ds, var, cls):
        d = cc[(cc.dataset == ds) & (cc.variant == var) & (cc.predicted_stratum == "all") & (cc["class"] == cls)]
        return d.coverage.iloc[0]

    def aptos(table):
        return lambda v, c: table[(table.variant == v) & (table.subset == ("class_1" if c == "referable" else "class_0"))].coverage.iloc[0]

    rows = [("EyePACS\ntest", lambda v, c: get_cc("eyepacs_test", v, c)), ("Messidor-2", lambda v, c: get_cc("messidor2", v, c)),
            ("APTOS\n(EyePACS cal.)", aptos(h)), ("APTOS\n(local cal.)", aptos(hl))]
    for j, (var, c_) in enumerate([("mondrian_pred", C["pred"]), ("mondrian_pred_x_class", C["xcls"])]):
        for cls, m, fill in [("referable", "o", True), ("non_referable", "s", False)]:
            y = [f(var, cls) for _, f in rows]
            x = np.arange(4) + (-0.17 if j == 0 else 0.17)
            ax.plot(x, y, marker=m, ls="none", ms=3.5, color=c_, mfc=c_ if fill else "white", mew=0.8)
    ax.axhline(0.90, ls="--", lw=0.6, color="k")
    ax.set_xticks(range(4))
    ax.set_xticklabels([r for r, _ in rows], fontsize=6)
    ax.set_ylabel("Class-conditional coverage")
    ax.set_ylim(0.6, 1.02)
    ax.set_title("(c) Coverage by class across datasets", fontsize=7.2, loc="left")
    plt.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(out / "fig2_coverage.pdf")
    fig.savefig(out / "fig2_coverage.png", dpi=220)


def figure3(results: Path, out: Path) -> None:
    C = COLOURS
    u = pd.read_csv(results / "paper_figures" / "fig5_uncertainty_values.csv")
    ag = json.load(open(results / "test_evaluation" / "severe_agreement_12nov.json"))
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 1.85), gridspec_kw=dict(width_ratios=[1, 1.25, 1.1]))
    for ax, axis, groups, xl, title in [
            (axs[0], "EyeQ stratum", ["Good", "Usable", "Reject"], "EyeQ quality stratum (test)", "(a) Real quality"),
            (axs[1], "synthetic level", ["none", "mild", "moderate", "severe"], "retdeg level (Good test images)", "(b) Synthetic degradation")]:
        for kind, c_, m in [("epistemic", C["eyeq"], "o"), ("aleatoric", "#e07b00", "s")]:
            d = u[(u.axis == axis) & (u.kind == kind)].set_index("group").loc[groups]
            b = d["mean"].iloc[0]
            ax.errorbar(range(len(groups)), d["mean"] / b, yerr=[(d["mean"] - d["low"]) / b, (d["high"] - d["mean"]) / b],
                        marker=m, ms=3.2, lw=0.9, capsize=1.5, color=c_,
                        label=("Epistemic (mutual information)" if kind == "epistemic" else "Aleatoric (expected entropy)"))
        ax.axhline(1, lw=0.5, color="k", ls=":")
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g.capitalize() for g in groups])
        ax.set_xlabel(xl)
        ax.set_ylabel("Relative mean uncertainty")
        ax.set_title(title, fontsize=7.2, loc="left")
    axs[0].legend(loc="upper left", fontsize=5.6)
    ax = axs[2]
    lv = ["none", "mild", "moderate", "severe"]
    for r, c_, m in [("a", C["marg"], "^"), ("b", "#e07b00", "s"), ("c", C["eyeq"], "o")]:
        y = [ag[f"{r}/{level}"]["referable_all_members_not_referable"]["share"] for level in lv]
        ax.plot(range(4), y, marker=m, ms=3.2, lw=0.9, color=c_, label=f"Regime ({r})")
    ax.set_xticks(range(4))
    ax.set_xticklabels([level.capitalize() for level in lv])
    ax.set_xlabel("retdeg level (Good test images)")
    ax.set_ylabel("Referable, 5/5 members\npredict non-referable")
    ax.set_ylim(0, 0.75)
    ax.legend(loc="upper left", fontsize=5.6)
    ax.set_title("(c) Unanimous false negatives", fontsize=7.2, loc="left")
    plt.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(out / "fig3_uncertainty.pdf")
    fig.savefig(out / "fig3_uncertainty.png", dpi=220)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42})
    figure2(args.results, args.output)
    figure3(args.results, args.output)


if __name__ == "__main__":
    main()
