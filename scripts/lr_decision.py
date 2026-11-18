"""Pre-registered learning-rate decision.

The winner is the lr with the highest val AUC (best epoch) among {5e-5, 1e-4, 2e-4}, all on
regime (a), member 0. If the winner beats 1e-4 by less than 0.002, 1e-4 stays. Only val is
read: each run's history.json, written by the training script. Standard library only, so it
runs on the host.

Usage: python3 scripts/lr_decision.py --run 5e-5=DIR --run 1e-4=DIR --run 2e-4=DIR --output FILE
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_LR = "1e-4"
MARGIN = 0.002


def best_auc(run_dir: Path) -> tuple[float, int]:
    if not (run_dir / "_SUCCESS").is_file():
        raise SystemExit(f"No _SUCCESS in {run_dir}: the decision is not taken.")
    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    best = max(history, key=lambda record: record["val_auc"])
    return float(best["val_auc"]), int(best["epoch"])


def decide(aucs: dict[str, float], default: str = DEFAULT_LR, margin: float = MARGIN) -> str:
    winner = max(aucs, key=aucs.get)
    if winner != default and aucs[winner] - aucs[default] < margin:
        return default
    return winner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, help="LR=RUN_DIR")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = dict(item.split("=", 1) for item in args.run)
    if set(runs) != {"5e-5", "1e-4", "2e-4"}:
        raise SystemExit(f"Expected the three pre-registered learning rates, got {sorted(runs)}")
    results = {lr: best_auc(Path(path)) for lr, path in runs.items()}
    chosen = decide({lr: auc for lr, (auc, _) in results.items()})
    decision = {"chosen_lr": chosen, "rule": f"max val AUC; keep {DEFAULT_LR} if the gain is < {MARGIN}",
                "runs": {lr: {"run_dir": runs[lr], "best_val_auc": auc, "best_epoch": epoch}
                         for lr, (auc, epoch) in results.items()}}
    args.output.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
