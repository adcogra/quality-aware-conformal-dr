#!/usr/bin/env python
"""Coverage of referable and non-referable images by predicted stratum (descriptive, no contrasts).

Added after the test set was opened; descriptive. The coverage by class that the plan lists, for EyePACS test and Messidor-2, with the two LAC variants of regime (c)
used in H4: Mondrian by predicted stratum and Mondrian by predicted stratum x class. Nothing is
fitted: it reads the saved per-image predictions (p_temperature, predicted_stratum, label) of the
opened test run and its thresholds.json, and builds the sets with the frozen conformal functions
(through retdx.eval.h4). APTOS is not computed here: its table comes from the H4 run.

    python scripts/coverage_by_class.py --phase4-dir DIR --output FILE.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from retdx.eval.h4 import prediction_sets, thresholds_from_json

STRATA = ("Good", "Usable", "Reject")
VARIANTS = ("mondrian_pred", "mondrian_pred_x_class")


def coverage_rows(dataset: str, rows: list[dict], thresholds: dict) -> list[dict]:
    p = np.array([float(r["p_temperature"]) for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    strata = np.array([r["predicted_stratum"] for r in rows], dtype=object)
    sets = prediction_sets(p, strata, thresholds)
    out = []
    for variant in VARIANTS:
        covered = sets[variant][np.arange(len(y)), y]
        for stratum in ("all",) + STRATA:
            in_s = np.ones(len(y), bool) if stratum == "all" else strata == stratum
            for cls, name in ((None, "all"), (1, "referable"), (0, "non_referable")):
                mask = in_s if cls is None else in_s & (y == cls)
                n = int(mask.sum())
                out.append({"dataset": dataset, "variant": variant, "predicted_stratum": stratum, "class": name,
                            "n": n, "covered": int(covered[mask].sum()),
                            "coverage": float(covered[mask].mean()) if n else float("nan")})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--phase4-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    thresholds = thresholds_from_json(json.loads((args.phase4_dir / "thresholds.json").read_text())["thresholds"])
    result = []
    for dataset, name in (("eyepacs_test", "c__test.csv"), ("messidor2", "c__messidor2.csv")):
        with open(args.phase4_dir / "predictions" / name, newline="") as f:
            result += coverage_rows(dataset, list(csv.DictReader(f)), thresholds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print(f"done output={args.output} rows={len(result)}")


if __name__ == "__main__":
    main()
