"""Supplementary tables S6-S8, S11-S14, S18 and S19, and the values of Table III, as LaTeX rows.

- S6: AUC by stratum, Messidor-2 and synthetic levels (`auc`).
- S7: Table II with and without temperature (`untemp`; block B5d).
- S8: H3 with calib_C resampled in the nine ensembles (`h3res`; block B5b).
- S11: screening decisions with confidence intervals, LAC and APS, EyePACS, Messidor-2 and APTOS (`oper`; block B1).
  Table III of the paper takes its values from the same rows (block B1 and B2).
- S12: asymmetric alpha (`asym`; block B2).
- S13: calibration prevalence (`prev`; block B3).
- S14: local recalibration against n (`ncal`; block B4).
- S18: quality head on real and degraded images (`qhead`; block B7).
- S19: grade distribution (`grades`; block B8b).

    python paper/supp_tables_s6_s19_table3.py [--results results] [--output paper/tables/supp_tables_part2.json]
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def f(v, d=3):
    return f"{v:.{d}f}"


def pc(v):
    return f"{100 * v:.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("paper/tables/supp_tables_part2.json"))
    args = parser.parse_args()
    X = args.results
    B = X / "block_b"
    out = {}

    # S6: AUC
    a = pd.read_csv(X / "test_evaluation/auc_ci.csv")
    e = pd.read_csv(X / "test_evaluation/external.csv")
    L = []
    for rg, name in zip("abc", ["(a) standard", "(b) + \\retdeg", "(c) + quality head"]):
        def g(st, s="test", rg=rg):
            return a[(a.regime == rg) & (a.set == s) & (a.stratum == st)].iloc[0]
        r = g("Reject")
        m = e[(e.regime == rg) & (e.variant == "all") & (e.quantity == "auc")].iloc[0]
        cells = [name, f(g("all").auc), f(g("Good").auc), f(g("Usable").auc), f"{f(r.auc)} [{f(r.low)}, {f(r.high)}]",
                 f"{f(m.value)} [{f(m.low)}, {f(m.high)}]"]
        cells += [f(g("Good@" + lv, "test_good@" + lv).auc) for lv in ["mild", "moderate", "severe"]]
        L.append(" & ".join(cells) + "\\\\")
    out["auc"] = "\n".join(L)

    # S7: Table II with and without temperature (B5d)
    d = pd.read_csv(B / "B5d_table2_with_without_temperature.csv")
    L = []
    for _, r in d[d.temperature == True].iterrows():  # noqa: E712
        r2 = d[(d.temperature == False) & (d.contrast == r.contrast) & (d.family == r.family)].iloc[0]  # noqa: E712
        dd = 4 if "H1" in r.family else 3
        fam = r.family.split(" ")[0]
        con = r.contrast.replace("Usable+Reject", "U$\\cup$R").replace("mondrian_eyeq", "Mondrian-EyeQ") \
            .replace("mondrian_pred", "Mondrian-pred.").replace("epistemic minus aleatoric (EyeQ)", "epistemic$-$aleatoric") \
            .replace("b-a", "(b)$-$(a)").replace("c-a", "(c)$-$(a)")

        def dec(x):
            return "acc." if x.accepted else ("n.c." if (str(x.confirmatory) == "False") else "rej.")
        L.append(f"{fam} & {con} & [{f(r.low_95, dd)}, {f(r.high_95, dd)}] {dec(r)} & [{f(r2.low_95, dd)}, {f(r2.high_95, dd)}] {dec(r2)}\\\\"
                 .replace("-0.", "$-$0."))
    out["untemp"] = "\n".join(L)

    # S8: H3 with calib_C resampled, nine ensembles (B5b)
    d = pd.read_csv(B / "B5b_h3_calibC_resampled_9_ensembles.csv")
    L = []
    for (ens, rg), grp in d.groupby(["ensemble", "regime"], sort=False):
        row = [ens.replace("core", "primary").replace("s2", "2nd").replace("s3", "3rd"), f"({rg})"]
        for st in ["H3a", "H3b", "H3c"]:
            x = grp[grp.step.str.startswith(st)].iloc[0]
            row.append(f"[{f(x.low_95)}, {f(x.high_95)}]" + ("" if x.accepted else "$^{\\times}$"))
        L.append(" & ".join(row) + "\\\\")
    out["h3res"] = "\n".join(L)

    # S11 and Table III: screening decisions (B1)
    b = pd.read_csv(B / "B1_operational.csv")
    pt = pd.read_csv(B / "B1_operational_patient.csv")
    names = {"marginal": "Marginal", "mondrian_pred": "Mondrian-pred.", "defer_reject_pred": "Defer pred.\\ Reject",
             "pred_x_class": "Stratum$\\times$class", "mondrian_eyeq": "Mondrian-EyeQ$^\\dagger$", "eyeq_x_class": "EyeQ$\\times$class$^\\dagger$"}
    L = []
    for ds, dn, rej in [("eyepacs_test", "EyePACS", "eyeq_Reject"), ("messidor2", "Messidor-2", "pred_Reject"), ("aptos2019", "APTOS", "pred_Reject")]:
        for me in (["lac", "aps"] if ds == "eyepacs_test" else ["lac"]):
            strs = ["marginal", "mondrian_pred", "defer_reject_pred", "pred_x_class"]
            for i, st in enumerate(strs):
                q = b[(b.dataset == ds) & (b.method == me) & (b.strategy == st)]

                def g(sub, m, q=q):
                    return q[(q.subset == sub) & (q.metric == m)].iloc[0]
                sf = g(rej, "missed_referable")
                cells = [(f"{dn}, {me.upper()}" if i == 0 else ""), names[st], pc(g("all", "automatic").value), pc(g("all", "frac_set_empty").value),
                         f"{pc(g('all', 'sensitivity_system').value)} [{pc(g('all', 'sensitivity_system').low)}, {pc(g('all', 'sensitivity_system').high)}]",
                         f"{pc(g('all', 'specificity_system').value)}", f"{pc(sf.value)} [{pc(sf.low)}, {pc(sf.high)}]", pc(g(rej, "deferred").value)]
                p = pt[(pt.dataset == ds) & (pt.method == me) & (pt.strategy == st) & (pt.metric == "missed_referable")]
                cells.append(pc(p.value.iloc[0]) if len(p) else "--")
                L.append(" & ".join(cells) + "\\\\")
            L.append("\\midrule")
    out["oper"] = "\n".join(L[:-1])

    # S12: asymmetric alpha (B2)
    d = pd.read_csv(B / "B2_asymmetric_alpha.csv")
    q = d[(d.dataset == "eyepacs_test") & (d.grouping == "pred")]
    L = []
    for (a1, a0), grp in q.groupby(["alpha_1", "alpha_0"]):
        def v(sub, m, grp=grp):
            return grp[(grp.subset == sub) & (grp.metric == m)].value.iloc[0]
        L.append(f"{a1:.2f} & {a0:.2f} & {f(v('all', 'coverage_referable'))} & {f(v('all', 'coverage_non_referable'))} & "
                 f"{pc(v('all', 'missed_referable'))} & {pc(v('all', 'deferred'))} & {pc(v('eyeq_Reject', 'missed_referable'))} & "
                 f"{pc(v('eyeq_Reject', 'deferred'))}\\\\")
    out["asym"] = "\n".join(L)

    # S13: calibration prevalence (B3)
    d = pd.read_csv(B / "B3_prevalence_summary.csv")
    L = []
    for part, pn in [("recalibrated_on_calib_C_at_prevalence", "Recalibrated on $\\Dcal$ at prevalence $\\pi$"),
                     ("control_test_resampled_original_thresholds", "Test resampled at prevalence $\\pi$, original thresholds")]:
        L.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{pn}}}}}\\\\")
        for me, mn in [("mondrian_pred", "Mondrian-pred."), ("pred_x_class", "Stratum$\\times$class")]:
            for qn, ql in [("coverage_referable_all", "cov.\\ referable"), ("coverage_non_referable_all", "cov.\\ non-referable"),
                           ("missed_referable_all", "missed referral")]:
                row = [mn if qn.startswith("coverage_ref") else "", ql]
                for pv in [0.1, 0.2, 0.4, 0.6]:
                    x = d[(d.part == part) & (d.method == me) & (d.quantity == qn) & (d.prevalence == pv)].iloc[0]
                    row.append(f"{f(x['mean'])} [{f(x.p2_5, 2)}, {f(x.p97_5, 2)}]")
                L.append(" & ".join(row) + "\\\\")
    out["prev"] = "\n".join(L)

    # S14: local recalibration against n (B4)
    d = pd.read_csv(B / "B4_local_recalibration_summary.csv")
    L = []
    for n in [50, 100, 200, 300, 500, 750, 1000]:
        row = [str(n)]
        for ds in ["aptos2019", "messidor2"]:
            for me in ["marginal", "mondrian_pred", "pred_x_class"]:
                grp = d[(d.dataset == ds) & (d.method == me) & (d.n_cal_target == n)]
                c = grp[grp.quantity == "coverage"].iloc[0]
                inf = grp[grp.quantity == "frac_reps_any_infinite_cell"]["mean"].iloc[0]
                row.append(f"{f(c.p2_5, 2)} ({100 * inf:.0f})")
        L.append(" & ".join(row) + "\\\\")
    out["ncal"] = "\n".join(L)

    # S18: quality head on real and degraded images (B7)
    d = pd.read_csv(B / "B7_quality_head_on_degraded.csv")
    L = []
    for src, lab in [("test real EyeQ Good", "Real Good"), ("test real EyeQ Usable", "Real Usable"), ("test real EyeQ Reject", "Real Reject"),
                     ("test Good degraded at mild", "Good, mild"), ("test Good degraded at moderate", "Good, moderate"),
                     ("test Good degraded at severe", "Good, severe")]:
        grp = d[d.source == src].set_index("predicted_stratum").fraction
        L.append(f"{lab} & {pc(grp['Good'])} & {pc(grp['Usable'])} & {pc(grp['Reject'])}\\\\")
    out["qhead"] = "\n".join(L)

    # S19: grade distribution (B8b)
    d = pd.read_csv(B / "B8b_grades.csv")
    L = []
    for ds, eq, lab in [("eyepacs_test", "Good", "EyePACS, Good"), ("eyepacs_test", "Usable", "EyePACS, Usable"),
                        ("eyepacs_test", "Reject", "EyePACS, Reject"), ("eyepacs_test", "all", "EyePACS, all"),
                        ("messidor2", None, "Messidor-2"), ("aptos2019", None, "APTOS")]:
        grp = d[(d.dataset == ds) & ((d.eyeq == eq) if eq else d.eyeq.isna())].sort_values("grade")
        tot = grp.total.iloc[0]
        L.append(lab + " & " + " & ".join(pc(v / tot) for v in grp.n) + f" & {tot:,}\\\\")
    out["grades"] = "\n".join(L)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.output, "w"), indent=1)
    for k, v in out.items():
        print("==", k)
        print(v[:600])


if __name__ == "__main__":
    main()
