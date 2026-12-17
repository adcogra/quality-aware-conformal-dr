"""Supplementary Table S20: clinical assessment of retdeg realism and gradability, as LaTeX rows.

An ophthalmologist rated 36 shuffled images (protocol in docs/clinical_assessment_protocol.md): 30 good-quality
EyePACS train images degraded by retdeg (10 per level, calibrated configuration) and 6 real controls (2 per EyeQ
stratum). For each image: realistic (yes / no) and gradable for DR (yes / doubtful / no).

The table is built from aggregated counts only (results/clinical_assessment/assessment_summary.csv, one row per
group); no image and no per-image rating is distributed. The gradability counts are checked against
gradability_summary.csv, which was tabulated separately.

    python paper/supp_table_s20.py [--results results] [--output paper/tables/supp_table_s20.json]
"""

import argparse
import csv
import json
from pathlib import Path

GROUPS = [("mild", "Simulated, mild"), ("moderate", "Simulated, moderate"), ("severe", "Simulated, severe"),
          ("real_Good", "Real control, Good"), ("real_Usable", "Real control, Usable"), ("real_Reject", "Real control, Reject")]
COUNTS = ["n", "realistic_yes", "realistic_no", "gradable_yes", "gradable_doubtful", "gradable_no"]


def read_counts(folder: Path) -> dict[str, dict[str, int]]:
    """Counts per group, checked for consistency and against the separate gradability summary."""
    with open(folder / "assessment_summary.csv", newline="", encoding="utf-8") as f:
        counts = {r["group"]: {k: int(r[k]) for k in COUNTS} for r in csv.DictReader(f)}
    if set(counts) != {g for g, _ in GROUPS}:
        raise ValueError(f"unexpected groups: {sorted(counts)}")
    for g, c in counts.items():
        if c["realistic_yes"] + c["realistic_no"] != c["n"] or c["gradable_yes"] + c["gradable_doubtful"] + c["gradable_no"] != c["n"]:
            raise ValueError(f"counts of {g} do not add up to n")
    with open(folder / "gradability_summary.csv", newline="", encoding="utf-8") as f:
        separate = {r["level"]: r for r in csv.DictReader(f)}
    for g, c in counts.items():
        for k in ("yes", "doubtful", "no"):
            if int(separate[g][k]) != c[f"gradable_{k}"]:
                raise ValueError(f"gradable {k} of {g} differs from gradability_summary.csv")
    return counts


def cell(k: int, n: int) -> str:
    return f"{k} ({100 * k / n:.1f})"


def row(label: str, c: dict[str, int]) -> str:
    return " & ".join([label, str(c["n"]), cell(c["realistic_yes"], c["n"]), cell(c["gradable_yes"], c["n"]),
                       cell(c["gradable_doubtful"], c["n"]), cell(c["gradable_no"], c["n"])]) + "\\\\"


def table_s20(counts: dict[str, dict[str, int]]) -> dict[str, str]:
    """Rows: each group, then the totals of simulated images and of real controls."""
    lines = [row(label, counts[g]) for g, label in GROUPS[:3]]
    simulated = {k: sum(counts[g][k] for g, _ in GROUPS[:3]) for k in COUNTS}
    lines.append("\\midrule\n" + row("Simulated, all", simulated))
    lines.append("\\midrule")
    lines += [row(label, counts[g]) for g, label in GROUPS[3:]]
    real = {k: sum(counts[g][k] for g, _ in GROUPS[3:]) for k in COUNTS}
    lines.append("\\midrule\n" + row("Real controls, all", real))
    return {"clinical": "\n".join(lines)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("paper/tables/supp_table_s20.json"))
    args = parser.parse_args()
    out = table_s20(read_counts(args.results / "clinical_assessment"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.output, "w", encoding="utf-8"), indent=1)
    print(out["clinical"])


if __name__ == "__main__":
    main()
