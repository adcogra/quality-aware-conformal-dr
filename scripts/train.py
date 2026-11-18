"""Train one P1 model: python scripts/train.py regime=a member=0 [data=debug machine=...].

Builds the train and val tables from the frozen manifest (hash checked; test and reserved_p4
unreachable), trains with the regime's augmentation, logs to MLflow, and writes `_SUCCESS`
and the records.csv row only when everything finished.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf, open_dict

from retdx.data.dataset import load_table
from retdx.engine.config_schema import validate_train_config
from retdx.engine.success import write_success
from retdx.engine.traceability import get_git_state, get_image_tag, require_traceable, seed_everything
from retdx.engine.tracking import start_tracking
from retdx.engine.train import check_training_partitions, finish_run, train_model

REPO_ROOT = Path(__file__).resolve().parents[1]


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    validate_train_config(cfg)
    check_training_partitions(cfg.data.train, cfg.data.val)
    state = get_git_state(REPO_ROOT)
    require_traceable(state, cfg.debug)
    with open_dict(cfg):
        # Pre-registered seeds: member k of every regime uses ensemble_seeds[k].
        cfg.seed = int(cfg.mc_dropout_seed if cfg.mc_dropout else cfg.ensemble_seeds[cfg.member])
        if cfg.mc_dropout:
            if cfg.regime != "c":
                raise ValueError("The MC-dropout member belongs to regime (c).")
            cfg.head_dropout = cfg.mc_dropout_p
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    common = {"manifest": cfg.data.manifest, "records": cfg.data.records, "expected_sha256": cfg.data.manifest_sha256,
              "image_root": cfg.data.image_root, "partition_column": cfg.data.partition_column}
    train_table = load_table(partitions=(cfg.data.train,), **common)
    val_table = load_table(partitions=(cfg.data.val,), **common)
    print(f"train={len(train_table)} val={len(val_table)} device={device}", flush=True)

    # The seed is part of the name and of the run id, so ensemble members stay distinct and can
    # be grouped by regime later.
    run_name = f"regime_{cfg.regime}{'_mc' if cfg.mc_dropout else ''}_member{cfg.member}_seed{cfg.seed}"
    run_id = os.environ.get("RETDX_RUN_ID") or datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{state.commit[:8]}_{run_name}"
    run_dir = Path(cfg.output_dir) / run_name / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    config = OmegaConf.to_container(cfg, resolve=True)

    import mlflow

    with start_tracking(cfg.machine, REPO_ROOT, cfg.experiment, state):
        mlflow.set_tags({"regime": cfg.regime, "member": cfg.member, "seed": cfg.seed, "mc_dropout": cfg.mc_dropout,
                         "run_name": run_name, "data": cfg.data.partition_column, "debug": cfg.debug})
        mlflow.log_dict(config, "config.json")
        result = train_model(cfg, train_table, val_table, run_dir, device, log_metrics=mlflow.log_metrics)
        mlflow.log_metrics({"best_val_auc": result.best_val_auc, "best_epoch": result.best_epoch})
    finish_run(run_dir, Path(cfg.records), commit=state.commit, image=get_image_tag(), config=config,
               manifest_sha256=cfg.data.manifest_sha256, result=result, run_name=run_name)
    job_output = os.environ.get("RETDX_JOB_OUTPUT")
    if cfg.job_success and job_output:
        # One run per job: the job's marker is the run's.
        write_success(job_output, commit=state.commit, image=get_image_tag(), config=config,
                      manifest_sha256=cfg.data.manifest_sha256)
    print(f"done run_dir={run_dir} best_val_auc={result.best_val_auc:.4f} epoch={result.best_epoch}", flush=True)


if __name__ == "__main__":
    main()
