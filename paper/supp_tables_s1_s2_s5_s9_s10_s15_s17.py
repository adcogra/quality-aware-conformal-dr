"""Supplementary tables S1, S2, S5, S9, S10, S15 and S17 (and the seed and pose-stress tables), as LaTeX rows.

- S1: cause ranges of the calibrated retdeg configuration, by level (`causes`).
- S2: calibration distances of the final configuration on the validation sample (`calib`).
- S5: power of H3 and of the H1 non-inferiority (`powh3`, `powh1`).
- S9: coverage by regime and conformal variant (`covreg`).
- S10: Reject coverage by score, alpha and temperature (`covset`).
- S17: Messidor-2 (`mess`).
- Seed extension (`seeds`) and pose stress (`pose`).
- S15 (ensemble against MC-dropout, regime c) is read from the rows printed at the end.

    python paper/supp_tables_s1_s2_s5_s9_s10_s15_s17.py [--repo .] [--output paper/tables/supp_tables_part1.json]
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml


def f(x, d=3):
    return f"{x:.{d}f}"


def rng(a):
    a = [float(v) for v in a]
    return f"{a[0]:g}" if a[0] == a[1] else f"{a[0]:g}--{a[1]:g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("paper/tables/supp_tables_part1.json"))
    args = parser.parse_args()
    R = args.repo
    results = R / "results"
    out = {}

    # S1: cause ranges
    y = yaml.safe_load(open(R / "packages/retdeg/src/retdeg/config/calibrated.yaml"))
    names = {"pose": "Pose", "pupil": "Pupil", "blink": "Blink", "motion": "Motion", "focus": "Focus",
             "exposure": "Exposure", "opacity": "Opacity"}
    par = {"pose": [("delta_mm", "$\\|\\boldsymbol\\delta\\|$ (mm)"), ("theta_deg", "$\\|\\boldsymbol\\theta\\|$ ($^\\circ$)"),
                    ("distance_mm", "$|\\Delta d|$ (mm)")],
           "pupil": [("pupil_mm", "$p$ (mm)")], "blink": [("blink", "$b$ (fraction)")],
           "motion": [("motion_speed_mm_s", "$v$ (mm/s)")], "focus": [("focus_error_mm", "$|\\epsilon_f|$ (mm)")],
           "exposure": [("exposure_gain", "$g$"), ("shot_noise", "$a_s$"), ("read_noise", "$a_r$")],
           "opacity": [("opacity", "$o$")]}
    L = []
    for c, ps in par.items():
        for i, (k, lab) in enumerate(ps):
            row = [names[c] if i == 0 else "", lab]
            for lv in ["mild", "moderate", "severe"]:
                cc = y["severity"][lv]["causes"][c]
                row.append(f"{rng(cc[k])}" + (f" ({cc['weight']:g})" if i == 0 else ""))
            L.append(" & ".join(row) + "\\\\")
    L.append("\\midrule")
    L.append(" & causes $K=1,2,3$ & " + " & ".join(", ".join(f"{v:g}" for v in y["severity"][lv]["n_causes"])
                                               for lv in ["mild", "moderate", "severe"]) + "\\\\")
    L.append(" & JPEG quality $Q$ & " + " & ".join(rng(y["severity"][lv]["jpeg_quality"]) for lv in ["mild", "moderate", "severe"]) + "\\\\")
    out["causes"] = "\n".join(L)

    # S2: calibration distances of the final configuration (validation sample)
    d = pd.read_csv(results / "retdeg/calibration_final_validation/distance.csv")
    dn = {"sharpness": "Sharpness", "brightness": "Brightness", "non_uniformity": "Non-uniformity",
          "visible_field": "Visible field", "detail_contrast": "Detail contrast", "peripheral_reflex": "Peripheral reflex"}
    L = []
    for k in dn:
        row = [dn[k]]
        for lv in ["mild", "moderate", "severe"]:
            r = d[(d.descriptor == k) & (d.level == lv)].iloc[0]
            row += [f(r.Good, 2), f(r.Usable, 2), f(r.Reject, 2)]
        L.append(" & ".join(row) + "\\\\")
    row = ["Mean"]
    for lv in ["mild", "moderate", "severe"]:
        q = d[d.level == lv]
        row += [f(q.Good.mean(), 2), f(q.Usable.mean(), 2), f(q.Reject.mean(), 2)]
    L.append("\\midrule\n" + " & ".join(row) + "\\\\")
    out["calib"] = "\n".join(L)

    # S5: power
    p = json.load(open(results / "power/power_h3_h1_cb30a45.json"))
    L = []
    for k, v in p["h3"].items():
        kv = dict(t.split("=") for t in k.split())
        pw = v["power"]
        L.append(f"{kv['rho_eye']} & {kv['true_marginal']} & {kv['pred_calib']} & {f(pw['H3a'], 2)} & "
                 f"{f(pw['H3b delta=0.025'], 2)} & {f(pw['H3b delta=0.03'], 2)} & {f(pw['H3c delta=0.025'], 2)} & "
                 f"{f(pw['H3c delta=0.03'], 2)}\\\\")
    out["powh3"] = "\n".join(L)
    L = []
    for k, v in p["h1"].items():
        kv = dict(t.split("=") for t in k.split())
        pw = v["power"]
        L.append(f"{kv['auc']} & {kv['score_corr']} & {f(pw['Delta=0.01'], 2)} & {f(pw['Delta=0.015'], 2)} & "
                 f"{f(pw['Delta=0.02'], 2)} & {f(v['mean_half_width_95'], 4)}\\\\")
    out["powh1"] = "\n".join(L)

    # S10: Reject coverage (and mean set size) by temperature, alpha and score, regime c
    c = pd.read_csv(results / "test_evaluation/coverage.csv")
    G = ["marginal", "mondrian_eyeq", "mondrian_pred", "mondrian_pred_x_class"]
    L = []
    for T in [True, False]:
        for a in [0.1, 0.05]:
            for m in ["lac", "aps"]:
                q = c[(c.set == "test") & (c.regime == "c") & (c.temperature == T) & (c.alpha == a) & (c.method == m)
                      & (c.subset == "group_Reject")].set_index("grouping")
                row = [("yes" if T else "no"), f"{a:.2f}", m.upper()] + [f"{f(q.loc[g, 'coverage'])} ({f(q.loc[g, 'mean_size'], 2)})" for g in G]
                L.append(" & ".join(row) + "\\\\")
    out["covset"] = "\n".join(L)

    # S9: coverage by regime and variant (primary configuration), with the Reject positives and missed referables
    L = []
    for rg in "abc":
        for g, gn in [("marginal", "Marginal"), ("mondrian_eyeq", "Mondrian-EyeQ"), ("mondrian_pred", "Mondrian-pred."),
                      ("mondrian_eyeq_x_class", "EyeQ$\\times$class"), ("mondrian_pred_x_class", "Pred.$\\times$class")]:
            q = c[(c.set == "test") & (c.regime == rg) & (c.temperature) & (c.alpha == 0.1) & (c.method == "lac")
                  & (c.grouping == g)].set_index("subset")
            row = [f"({rg})" if g == "marginal" else "", gn] + [f(q.loc[s, "coverage"]) for s in ["all", "group_Good", "group_Usable", "group_Reject"]] \
                + [f(q.loc["group_Reject_class_1", "coverage"]), f(q.loc["group_Reject", "missed_referable_rate"]),
                   f(q.loc["group_Reject", "mean_size"], 2)]
            L.append(" & ".join(row) + "\\\\")
        if rg != "c":
            L.append("\\midrule")
    out["covreg"] = "\n".join(L)

    # Seed extension: intervals that combine the three ensembles
    s = pd.read_csv(results / "seeds/combined/combined_sequences.csv")
    L = []
    for _, r in s.iterrows():
        fam = r.family.replace("H1 (fixed sequence), mean of 3 ensembles", "H1").replace("H3 LAC, conditional on calib_C, ", "H3, ") \
            .replace(", mean of 3 ensembles", "")
        con = r.contrast.replace("low (Usable+Reject)", "U$\\cup$R")

        def est(v, fam=fam):
            return f(v, 4) if "H1" in fam else f(v)
        vals = [r.core_estimate, r.s2_estimate, r.s3_estimate]
        L.append(f"{fam} & {con} & {est(r.estimate)} [{est(r.low_95)}, {est(r.high_95)}] & "
                 + " / ".join(est(v) if pd.notna(v) else "--" for v in vals) + f" & {'yes' if r.accepted else 'no'}\\\\")
    out["seeds"] = "\n".join(L)

    # Pose stress
    ps = pd.read_csv(results / "test_evaluation/pose_stress.csv")
    L = []
    for _, r in ps[ps.level != "all"].iterrows():
        L.append(f"({r.regime}) & {r.level} & {f(r.auc)} [{f(r.auc_low)}, {f(r.auc_high)}] & {f(r.visible_fraction_mean, 2)} & "
                 f"{f(r.epistemic_mean)} & {f(r.aleatoric_mean)} & {f(r.lac_mondrian_pred_coverage)} & "
                 f"{f(r.lac_mondrian_pred_class_1)} & {f(r.lac_mondrian_pred_missed_referable)}\\\\")
    out["pose"] = "\n".join(L)

    # S17: Messidor-2
    e = pd.read_csv(results / "test_evaluation/external.csv")
    L = []
    for rg in "abc":
        q = e[e.regime == rg].set_index(["variant", "quantity"])
        a, a2 = q.loc[("all", "auc")], q.loc[("one_image_per_duplicate", "auc")]
        m, mp = q.loc[("all", "lac_coverage_marginal")], q.loc[("all", "lac_coverage_mondrian_pred")]
        L.append(f"({rg}) & {f(a.value)} [{f(a.low)}, {f(a.high)}] & {f(a2.value)} & {f(m.value)} [{f(m.low)}, {f(m.high)}] & "
                 f"{f(mp.value)} [{f(mp.low)}, {f(mp.high)}]\\\\")
    out["mess"] = "\n".join(L)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.output, "w"), indent=1)

    # S15: ensemble against MC-dropout, regime c (rows printed for the table)
    u = pd.read_csv(results / "test_evaluation/uncertainty.csv")
    print(u[(u.regime == "c") & (u.set.isin(["spearman_eyeq", "auroc_reject_vs_good"]))].to_string())


if __name__ == "__main__":
    main()
