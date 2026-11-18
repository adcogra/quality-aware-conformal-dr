#!/usr/bin/env python
"""Extension A: dispersion between the core ensemble and the two extra seed ensembles (secondary).

Added after the test set was opened; secondary: the H1 and H3 sequences and the H2 family
repeated with each of the three ensembles, plus the dispersion between them. It fits and
resamples nothing: it only
reads the tables that the frozen evaluate.py wrote for each ensemble (same options, same test)
and lays them side by side. The confirmatory result stays the core's.

    python scripts/seed_dispersion.py --run core=DIR --run s2=DIR --run s3=DIR --output DIR

Outputs:
- sequences_by_seed.csv: every step of the H1/H3 sequences and the H2 family, with its interval
  and verdict (met / accepted) per ensemble, and how many ensembles accept it.
- estimates_by_seed.csv: point estimates (AUC by regime and stratum, AUC differences, conformal
  coverage, mean set size and missed-referable rate with temperature) per ensemble, with mean,
  sample standard deviation, minimum, maximum and range over the ensembles.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

# table -> (key columns, value columns)
ESTIMATES = {
    "auc_ci.csv": (("regime", "set", "stratum"), ("auc",)),
    "auc_differences.csv": (("contrast", "set", "stratum"), ("difference",)),
    "coverage.csv": (("regime", "set", "temperature", "alpha", "method", "grouping", "subset"),
                     ("coverage", "mean_size", "missed_referable_rate")),
}
SEQUENCE_KEY = ("family", "contrast")
SEQUENCE_VALUES = ("low_95", "high_95", "met", "accepted", "low_adjusted", "high_adjusted", "met_adjusted")


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def index(rows: list[dict], key: tuple[str, ...], what: str) -> dict:
    out = {}
    for row in rows:
        k = tuple(row[c] for c in key)
        if k in out:
            raise SystemExit(f"duplicate key {k} in {what}")
        out[k] = row
    return out


def same_keys(indexed: dict[str, dict], what: str) -> list:
    keys = [set(d) for d in indexed.values()]
    if any(k != keys[0] for k in keys):
        raise SystemExit(f"{what}: the ensembles do not have the same rows")
    return sorted(keys[0])


def number(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="append", required=True, help="NAME=EVALUATION_OUTPUT_DIR, in order")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = dict(item.split("=", 1) for item in args.run)
    if len(runs) < 2:
        raise SystemExit("need at least two ensembles")
    dirs = {name: Path(d) for name, d in runs.items()}
    for name, d in dirs.items():
        if not (d / "_SUCCESS").exists():
            raise SystemExit(f"{name}: no _SUCCESS in {d}")
    args.output.mkdir(parents=True, exist_ok=True)

    # Same options on every run, so the tables are comparable.
    summaries = {n: json.loads((d / "summary.json").read_text()) for n, d in dirs.items()}
    for field in ("eval", "phase4", "n_boot", "h3_delta", "h1_margin"):
        values = {n: s.get(field) for n, s in summaries.items()}
        if len(set(map(json.dumps, values.values()))) != 1:
            raise SystemExit(f"runs differ in {field}: {values}")

    seq = {n: index(read_csv(d / "sequences.csv"), SEQUENCE_KEY, f"{n}/sequences.csv") for n, d in dirs.items()}
    rows = []
    for key in same_keys(seq, "sequences.csv"):
        row = dict(zip(SEQUENCE_KEY, key))
        row["order"] = seq[next(iter(seq))][key]["order"]
        accepted = 0
        for n in runs:
            for col in SEQUENCE_VALUES:
                row[f"{n}_{col}"] = seq[n][key].get(col, "")
            accepted += seq[n][key].get("accepted", "") == "True"
        row["accepted_in"] = f"{accepted}/{len(runs)}"
        rows.append(row)
    write(args.output / "sequences_by_seed.csv", rows)

    rows = []
    for table, (key_cols, value_cols) in ESTIMATES.items():
        data = {n: index(read_csv(d / table), key_cols, f"{n}/{table}") for n, d in dirs.items()}
        for key in same_keys(data, table):
            for col in value_cols:
                values = {n: number(data[n][key].get(col)) for n in runs}
                if all(v is None for v in values.values()):
                    continue
                row = {"table": table, "key": "|".join(key), "quantity": col}
                row.update({n: "" if v is None else v for n, v in values.items()})
                present = [v for v in values.values() if v is not None]
                if len(present) == len(runs):
                    row.update(mean=statistics.fmean(present), sd=statistics.stdev(present),
                               min=min(present), max=max(present), range=max(present) - min(present))
                rows.append(row)
    write(args.output / "estimates_by_seed.csv", rows)
    (args.output / "_SUCCESS").write_text(json.dumps({"runs": runs}, indent=1) + "\n")
    print(f"done output={args.output}")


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
