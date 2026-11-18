"""H4 on APTOS 2019 (preregistration/analysis_plan_P1.md, section 7, tag h4-preregistered).

Pre-registered after the internal test set was opened and before APTOS was obtained. The
frozen evaluation (scripts/evaluate.py, tag eval-code-frozen) is not changed: its `infer` is
imported and used as is, and so are the conformal functions.

- Model: the 5-member ensemble of regime (c) of the core, the same runs as the opened test run
  (its summary.json), with its calib_T temperature. Stratum: predicted by the quality head of
  (c) (mean softmax over the members), as in evaluate.py.
- Thresholds: those of calib_C in the opened test run (thresholds.json), not recalibrated.
- Checks before APTOS: calib_C is inferred again and must give the saved probabilities of the
  opened run, and the thresholds recomputed from them must equal thresholds.json.
- Output: h4.json (decision, primary and secondary results, counts), CSV tables, per-image
  predictions (not distributed) and _SUCCESS.

Usage (inside the container, via jobs/eval_h4_aptos.sh):
  python scripts/evaluate_h4.py --phase4-dir DIR --output DIR --open-aptos [--n-boot 2000] [machine=...]
  python scripts/evaluate_h4.py --phase4-dir DIR --output DIR --rehearsal N   (N val patients in place of APTOS)

`--rehearsal N` runs the whole path on N val patients shaped as an external set, without
opening APTOS: a debug run whose numbers are not results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evaluate import STRATA, infer  # noqa: E402  (frozen code, imported unchanged)

from retdx.data.dataset import load_table  # noqa: E402
from retdx.data.external import as_external, load_aptos2019  # noqa: E402
from retdx.eval import h4  # noqa: E402
from retdx.eval.calibration import ensemble_probability  # noqa: E402
from retdx.eval.conformal import calibrate, calibrate_class_conditional  # noqa: E402
from retdx.eval.secondary import encode_sets  # noqa: E402

MAX_P_DIFF = 1e-3  # inference of calib_C must reproduce the saved probabilities


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predicted_strata(members: list[dict], name: str) -> np.ndarray:
    """As evaluate.py: mean softmax of the quality head over the members of (c)."""
    logits = np.stack([m["outputs"][name]["quality_logits"] for m in members])
    soft = np.exp(logits - logits.max(axis=2, keepdims=True))
    soft /= soft.sum(axis=2, keepdims=True)
    return np.array(STRATA, dtype=object)[soft.mean(axis=0).argmax(axis=1)]


def thresholds_close(a: dict, b: dict, tol: float = 1e-9) -> bool:
    return set(a) == set(b) and all(abs(a[k] - b[k]) <= tol or a[k] == b[k] for k in a)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase4-dir", type=Path, required=True, help="Output of the opened test run (tag test-opened)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--open-aptos", action="store_true", help="Required: APTOS is test data for H4")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=h4.SEED)
    parser.add_argument("--rehearsal", type=int, default=0, help="Rehearse on this many val patients (APTOS stays closed)")
    args, overrides = parser.parse_known_args()
    if args.open_aptos == bool(args.rehearsal):
        parser.error("pass exactly one of --open-aptos and --rehearsal N")
    with initialize_config_dir(config_dir=str(REPO_ROOT / "configs"), version_base=None):
        cfg = compose(config_name="train", overrides=overrides)
    started = time.time()
    out_dir = args.output
    if (out_dir / "_SUCCESS").exists():
        raise FileExistsError(f"{out_dir} already holds a finished H4 run")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((args.phase4_dir / "summary.json").read_text(encoding="utf-8"))
    frozen = json.loads((args.phase4_dir / "thresholds.json").read_text(encoding="utf-8"))
    runs = [Path(p) for p in summary["runs"]["c"]]
    temperature = float(summary["temperatures"]["c"])
    if len(runs) != 5:
        raise ValueError(f"Expected the 5 members of (c), got {len(runs)}")
    if frozen["alpha"] != h4.ALPHA or frozen["temperature"] is not True:
        raise ValueError("thresholds.json is not the alpha 0.10 set with temperature")
    thresholds = h4.thresholds_from_json(frozen["thresholds"])

    output_root = Path(cfg.machine.output_root)
    records = output_root / "preprocessed_ext" / "aptos2019_512" / "records.csv"
    # Duplicate components of APTOS (scripts/audit_duplicates_aptos.py): the bootstrap unit (plan, section 7).
    components = output_root / "audit" / "duplicates_aptos_v3" / "aptos_components.csv"
    labels = Path(cfg.machine.aptos2019_root) / "train.csv"
    common = {"manifest": cfg.data.manifest, "records": cfg.data.records, "expected_sha256": cfg.data.manifest_sha256,
              "image_root": cfg.data.image_root, "partition_column": cfg.data.partition_column, "phase4": False}
    if args.rehearsal:
        val = load_table(partitions=("val",), **common)
        external = as_external(val, args.rehearsal, args.seed).assign(diagnosis=lambda t: 2 * t["referable"])
        external = external.sort_values("image").reset_index(drop=True)
        # Clusters are the val patients (two eyes), which exercises components of more than one image.
    else:
        external = load_aptos2019(records, labels, open_aptos=True, components=components)
    tables = {"calib_C": load_table(partitions=("calib_C",), **common).reset_index(drop=True), "aptos2019": external}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    members = [infer(run, tables, cfg, device, out_dir / "cache" / "c" / run.name) for run in runs]
    logits = {name: np.stack([m["outputs"][name]["logit"] for m in members]) for name in tables}
    p = {name: ensemble_probability(logits[name], temperature) for name in tables}
    strata = {name: predicted_strata(members, name) for name in tables}

    # Checks against the opened test run, before anything is computed on APTOS.
    saved = pd.read_csv(args.phase4_dir / "predictions" / "c__calib_C.csv", dtype={"image": str})
    if saved["image"].tolist() != tables["calib_C"]["image"].astype(str).tolist():
        raise ValueError("calib_C order differs from the saved predictions")
    p_diff = float(np.abs(saved["p_temperature"].to_numpy() - p["calib_C"]).max())
    strata_mismatch = int((saved["predicted_stratum"].to_numpy(dtype=object) != strata["calib_C"]).sum())
    y_c = saved["label"].to_numpy().astype(int)
    from_saved = {"mondrian_pred": calibrate("lac", saved["p_temperature"].to_numpy(), y_c, h4.ALPHA,
                                             saved["predicted_stratum"].to_numpy(dtype=object)),
                  "mondrian_pred_x_class": calibrate_class_conditional("lac", saved["p_temperature"].to_numpy(), y_c, h4.ALPHA,
                                                                       saved["predicted_stratum"].to_numpy(dtype=object))}
    checks = {"calib_C_max_abs_p_diff": p_diff, "calib_C_predicted_stratum_mismatches": strata_mismatch,
              "thresholds_from_saved_predictions_equal_json": all(thresholds_close(from_saved[v], thresholds[v]) for v in h4.VARIANTS),
              "temperature_c": temperature, "runs_c": [str(r) for r in runs]}
    print(json.dumps(checks, indent=1), flush=True)
    if p_diff > MAX_P_DIFF or not checks["thresholds_from_saved_predictions_equal_json"]:
        raise ValueError(f"Inference or thresholds do not reproduce the opened test run: {checks}")

    aptos = tables["aptos2019"]
    y = aptos["referable"].to_numpy().astype(int)
    names = aptos["image"].astype(str).to_numpy()
    result = h4.h4_analysis(p["aptos2019"], y, strata["aptos2019"], names, thresholds, args.n_boot, args.seed,
                            clusters=aptos["cluster"].astype(str).to_numpy())
    sets = result.pop("_sets")
    crop_status = (aptos.assign(predicted_stratum=strata["aptos2019"]).groupby(["predicted_stratum", "status"]).size()
                   .rename("n").reset_index().to_dict(orient="records"))
    grades = aptos["diagnosis"].value_counts().sort_index()
    result.update({
        "checks": checks, "crop_status_by_predicted_stratum": crop_status,
        "n_images": int(len(aptos)), "n_referable": int(y.sum()), "grades": {str(k): int(v) for k, v in grades.items()},
        "thresholds_used": {"mondrian_pred": thresholds["mondrian_pred"],
                            "mondrian_pred_x_class": {f"{k[0]}|{k[1]}": v for k, v in thresholds["mondrian_pred_x_class"].items()}},
        "rehearsal": args.rehearsal, "n_boot": args.n_boot, "seed": args.seed, "seconds": round(time.time() - started, 1),
        "commit": os.environ.get("RETDX_GIT_COMMIT", "unknown"),
    })
    evaluation_half = set(result["local_recalibration"].pop("evaluation_image_names"))

    # Per-image predictions (not distributed), then the tables.
    frame = pd.DataFrame({"image": names, "diagnosis": aptos["diagnosis"].to_numpy(), "label": y, "status": aptos["status"].to_numpy(),
                          "cluster": aptos["cluster"].astype(str).to_numpy(),
                          "predicted_stratum": strata["aptos2019"], "p_temperature": p["aptos2019"],
                          "half": ["evaluation" if n in evaluation_half else "calibration" for n in names]})
    for k, row in enumerate(logits["aptos2019"]):
        frame[f"logit_member{k}"] = row
    for variant, used in sets.items():
        frame[f"set_lac_{variant}"] = encode_sets(used)
    (out_dir / "predictions").mkdir(exist_ok=True)
    frame.to_csv(out_dir / "predictions" / "c__aptos2019.csv", index=False)
    pd.DataFrame([result["primary_reject"], result["secondary_usable"]]).to_csv(out_dir / "h4_paired.csv", index=False)
    pd.DataFrame(result["sets"]).to_csv(out_dir / "h4_sets.csv", index=False)
    pd.DataFrame(result["counts"]).to_csv(out_dir / "h4_counts.csv", index=False)
    pd.DataFrame(result["local_recalibration"]["paired"]).to_csv(out_dir / "h4_local_paired.csv", index=False)
    pd.DataFrame(result["local_recalibration"]["sets"]).to_csv(out_dir / "h4_local_sets.csv", index=False)
    (out_dir / "h4.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")

    from retdx.engine.success import write_success
    from retdx.engine.traceability import get_git_state, get_image_tag

    for target in filter(None, [out_dir, os.environ.get("RETDX_JOB_OUTPUT")]):
        write_success(target, commit=get_git_state().commit, image=get_image_tag(),
                      config={"argv": sys.argv[1:], "cfg": OmegaConf.to_container(cfg, resolve=True)},
                      manifest_sha256=cfg.data.manifest_sha256,
                      extra={"analysis": "H4 rehearsal on val" if args.rehearsal else "H4 APTOS 2019", "rehearsal": args.rehearsal,
                             "aptos_records_sha256": None if args.rehearsal else sha256(records),
                             "aptos_labels_sha256": None if args.rehearsal else sha256(labels),
                             "aptos_components_sha256": None if args.rehearsal else sha256(components),
                             "thresholds_json_sha256": sha256(args.phase4_dir / "thresholds.json"), "runs_c": [str(r) for r in runs]})
    print(f"done output={out_dir} decision={json.dumps(result['decision'])}", flush=True)


if __name__ == "__main__":
    main()
