"""Power of H4 (APTOS 2019), declared before APTOS was obtained.

H4: in the predicted Reject stratum of APTOS, with the regime-(c) ensemble calibrated on EyePACS
calib_C and alpha = 0.10, the missed-referable rate (share of referable images whose prediction
set is exactly {not referable}) is lower with Mondrian stratum x class than with Mondrian by
stratum. Paired difference (stratum x class - stratum), bootstrap by image (APTOS has no patient
id); H4 holds if the upper limit of the 95% percentile interval is < 0.

Only sizes and the effect observed on EyePACS test enter (no APTOS data). Every image falls in
one of five cells: non-referable, or referable and missed by both variants, only by stratum,
only by stratum x class, or by neither. A bootstrap by image of n images is a multinomial draw
over the observed cell shares, which makes the simulation exact and fast.

  python scripts/power_h4.py --output FILE.json [--n-sim 2000] [--n-boot 2000] [--seed 20261112]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Paired counts among referable images of the predicted Reject stratum, regime (c), LAC, test
# (EyePACS): 626 referable; both variants miss 55, only Mondrian by stratum 96,
# only stratum x class 0, neither 475.
OBSERVED = {"both": 55 / 626, "only_stratum": 96 / 626, "only_x_class": 0 / 626}


def scenario_cells(prevalence: float, both: float, only_stratum: float, only_x: float) -> np.ndarray:
    """Cell probabilities of one image: [non-referable, both, only stratum, only x class, neither]."""
    neither = 1 - both - only_stratum - only_x
    if min(neither, both, only_stratum, only_x) < 0:
        raise ValueError("cell shares of referable images must be in [0, 1] and sum to at most 1")
    return np.array([1 - prevalence, prevalence * both, prevalence * only_stratum, prevalence * only_x, prevalence * neither])


def difference(counts: np.ndarray) -> np.ndarray:
    """Missed rate with stratum x class minus with stratum, from cell counts (..., 5)."""
    positives = counts[..., 1:].sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (counts[..., 3] - counts[..., 2]) / positives


def power(n: int, cells: np.ndarray, n_sim: int, n_boot: int, rng: np.random.Generator) -> dict:
    observed = rng.multinomial(n, cells, size=n_sim)                      # (n_sim, 5): one APTOS stratum per simulation
    shares = observed / n
    boots = np.stack([rng.multinomial(n, s, size=n_boot) for s in shares])  # (n_sim, n_boot, 5): bootstrap by image
    upper = np.nanquantile(difference(boots), 0.975, axis=1)
    return {"power": float(np.mean(upper < 0)), "mean_upper_95": float(np.nanmean(upper)),
            "mean_referable": float(observed[:, 1:].sum(axis=1).mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-sim", type=int, default=2000)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261112)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    effects = {
        "observed_eyepacs": (OBSERVED["both"], OBSERVED["only_stratum"], OBSERVED["only_x_class"]),
        "half_effect": (OBSERVED["both"], OBSERVED["only_stratum"] / 2, OBSERVED["only_x_class"]),
        "half_effect_with_discordance": (OBSERVED["both"], OBSERVED["only_stratum"] / 2, 0.02),
    }
    results = {}
    for name, (both, only_s, only_x) in effects.items():
        for prevalence in (0.29, 0.5):
            for n in (200, 400, 800):
                key = f"{name} prevalence={prevalence} n_reject_pred={n}"
                results[key] = power(n, scenario_cells(prevalence, both, only_s, only_x), args.n_sim, args.n_boot, rng)
                print(key, results[key], flush=True)
    out = {"hypothesis": "H4: upper 95% limit of (missed rate stratum x class - missed rate stratum) < 0, predicted Reject, APTOS",
           "observed_eyepacs_test": {"referable": 626, "both": 55, "only_stratum": 96, "only_x_class": 0, "neither": 475},
           "n_sim": args.n_sim, "n_boot": args.n_boot, "seed": args.seed, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
