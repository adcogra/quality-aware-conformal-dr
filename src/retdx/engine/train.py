"""Training of one P1 model (one ensemble member, or the MC-dropout member).

Regimes (analysis plan):

- (a) standard augmentation (flips, small rotation, crop, mild colour jitter);
- (b) (a) + retdeg on the GPU, on a fraction of each batch and on images of any quality;
- (c) (b) + a quality head trained with EyeQ, whose loss counts only on undegraded views.

Diagnostic loss: unweighted binary cross-entropy. Model selection: best AUC on the whole of
`val`. retdeg uses the frozen training configuration (`calibrated`), the training
mixture of levels (50% of samples degraded: 50% mild, 35% moderate, 15% severe) and the
truncation to at least 50% of visible retina. A run counts only if it writes `_SUCCESS` as
its last action; records.csv marks it `done` only then.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from retdx.data.dataset import Augmentation, FundusDataset
from retdx.engine.success import config_sha256, write_success
from retdx.metrics.classification import expected_calibration_error, roc_auc
from retdx.models.factory import create_model

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class TrainResult:
    best_epoch: int
    best_val_auc: float
    history: list[dict]
    checkpoint: Path


class Degrader:
    """retdeg on the GPU for regimes (b) and (c)."""

    def __init__(self, config_name: str, fraction: float, level_mix: dict[str, float], exclude: list[str], seed: int, device):
        from retdeg import ALL_FAMILIES, load_config

        self.config = load_config(config_name)
        self.fraction = fraction
        self.levels = list(level_mix)
        self.weights = torch.tensor([float(level_mix[name]) for name in self.levels])
        self.families = set(ALL_FAMILIES) - set(exclude)
        self.generator = torch.Generator(device).manual_seed(seed)
        self.cpu_generator = torch.Generator().manual_seed(seed)
        self.device = device

    def __call__(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Degrade a random `fraction` of the batch; returns the images and which were degraded."""
        from retdeg import TRAINING_MIN_VISIBLE_FRACTION, FieldOfView, degrade, field_support, sample_params

        batch = len(images)
        chosen = torch.rand(batch, generator=self.cpu_generator) < self.fraction
        if not chosen.any():
            return images, chosen.to(images.device)
        index = torch.nonzero(chosen).flatten().to(images.device)
        subset = images[index]
        draws = torch.multinomial(self.weights, len(index), replacement=True, generator=self.cpu_generator)
        levels = [self.levels[i] for i in draws.tolist()]
        fov = FieldOfView.centered(len(index), subset.shape[-1], self.device)
        support = field_support(subset, fov)
        pose, sensor = sample_params(levels, generator=self.generator, device=self.device, config=self.config,
                                     min_visible_fraction=TRAINING_MIN_VISIBLE_FRACTION, support=support, fov=fov)
        out = degrade(subset, fov, pose, sensor, enabled=self.families, generator=self.generator,
                      config=self.config, support=support).image
        images = images.clone()
        images[index] = out
        return images, chosen.to(images.device)


TRAINING_PARTITIONS = {"train": "val", "debug_train": "debug_val"}


def check_training_partitions(train: str, val: str) -> None:
    """Training reads only train and val: calib_T is for temperature scaling and calib_C for
    conformal prediction, and neither may influence a model."""
    if TRAINING_PARTITIONS.get(train) != val:
        raise ValueError(f"Training may only use train/val (or debug_train/debug_val), got {train}/{val}.")


def compute_loss(out: dict, labels: torch.Tensor, quality: torch.Tensor, degraded: torch.Tensor,
                 regime: str, quality_weight: float) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unweighted BCE, plus in regime (c) the quality cross-entropy on undegraded views with an
    EyeQ label only (quality index -1 means no label)."""
    loss = F.binary_cross_entropy_with_logits(out["logit"].float(), labels)
    quality_loss = None
    if regime == "c":
        usable = (quality >= 0) & ~degraded
        if usable.any():
            quality_loss = F.cross_entropy(out["quality_logits"][usable].float(), quality[usable])
            loss = loss + quality_weight * quality_loss
    return loss, quality_loss


def _normalise(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
    return (images - mean) / std


def _schedule(optimizer, step: int, total: int, warmup: int, base_lr: float) -> None:
    if step < warmup:
        lr = base_lr * (step + 1) / warmup
    else:
        progress = (step - warmup) / max(total - warmup, 1)
        lr = base_lr * 0.5 * (1 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = lr


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Logits, labels and dataset indices of a loader, in eval mode."""
    model.eval()
    logits, labels, indices = [], [], []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True).float() / 255
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(_normalise(images))
        logits.append(out["logit"].float().cpu())
        labels.append(batch["label"])
        indices.append(batch["index"])
    return torch.cat(logits).numpy(), torch.cat(labels).numpy(), torch.cat(indices).numpy()


def train_model(cfg, train_table, val_table, run_dir: Path, device: torch.device, log_metrics=None) -> TrainResult:
    """Train one model and keep the checkpoint with the best AUC on `val`."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    regime = cfg.regime
    if regime not in ("a", "b", "c"):
        raise ValueError(f"Unknown regime {regime}")
    augmentation = Augmentation(**cfg.augmentation)
    train_set = FundusDataset(train_table, cfg.size, augmentation, seed=cfg.seed)
    val_set = FundusDataset(val_table, cfg.size, None)
    loader_args = {"num_workers": cfg.workers, "pin_memory": device.type == "cuda", "persistent_workers": cfg.workers > 0}
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                              generator=torch.Generator().manual_seed(cfg.seed), **loader_args)
    val_loader = DataLoader(val_set, batch_size=cfg.batch_size * 2, shuffle=False, **loader_args)

    model = create_model(cfg.backbone, pretrained=cfg.pretrained, head_dropout=cfg.head_dropout,
                         quality_head=regime == "c").to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    degrader = None
    if regime in ("b", "c"):
        degrader = Degrader(cfg.retdeg.config, cfg.retdeg.fraction, dict(cfg.retdeg.level_mix),
                            list(cfg.retdeg.exclude_families), cfg.seed + 1, device)

    steps_per_epoch = len(train_loader)
    total = steps_per_epoch * cfg.epochs
    warmup = int(steps_per_epoch * cfg.warmup_epochs)
    checkpoint = run_dir / "checkpoints" / "best.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    history, best_auc, best_epoch, step = [], -1.0, -1, 0
    for epoch in range(cfg.epochs):
        train_set.set_epoch(epoch)
        model.train()
        started, losses, quality_losses = time.perf_counter(), [], []
        for batch in train_loader:
            _schedule(optimizer, step, total, warmup, cfg.lr)
            images = batch["image"].to(device, non_blocking=True).float() / 255
            labels = batch["label"].to(device)
            degraded = torch.zeros(len(images), dtype=torch.bool, device=device)
            if degrader is not None:
                images, degraded = degrader(images)
            images = _normalise(images).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                out = model(images)
                loss, quality_loss = compute_loss(out, labels, batch["quality"].to(device), degraded, regime,
                                                  cfg.quality_loss_weight)
            if quality_loss is not None:
                quality_losses.append(float(quality_loss.detach()))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
            step += 1
        train_seconds = time.perf_counter() - started
        logits, labels, _ = predict(model, val_loader, device)
        val_auc = roc_auc(labels, logits)
        val_loss = float(F.binary_cross_entropy_with_logits(torch.from_numpy(logits), torch.from_numpy(labels)))
        # Uncalibrated (T = 1) ECE of every epoch, for the supplementary learning curves.
        val_ece = float(expected_calibration_error(labels, 0.5 * (1 + np.tanh(logits / 2))))
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss, "val_auc": val_auc,
                  "val_ece": val_ece, "train_images_per_s": steps_per_epoch * cfg.batch_size / train_seconds}
        if quality_losses:
            record["train_quality_loss"] = float(np.mean(quality_losses))
        history.append(record)
        if log_metrics is not None:
            log_metrics({k: v for k, v in record.items() if k != "epoch"}, step=epoch)
        print(json.dumps(record), flush=True)
        if val_auc > best_auc:
            best_auc, best_epoch = val_auc, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_auc": val_auc}, checkpoint)
    return TrainResult(best_epoch, best_auc, history, checkpoint)


def append_record(records_path: Path, row: dict) -> None:
    """Append one row to the project's run registry (records.csv)."""
    records_path.parent.mkdir(parents=True, exist_ok=True)
    new = not records_path.exists()
    with open(records_path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def finish_run(run_dir: Path, records_path: Path, *, commit: str, image: str, config: dict, manifest_sha256: str,
               result: TrainResult, run_name: str) -> None:
    """Write `_SUCCESS` last, then mark the run `done` in records.csv."""
    (run_dir / "history.json").write_text(json.dumps(result.history, indent=2), encoding="utf-8")
    write_success(run_dir, commit=commit, image=image, config=config, manifest_sha256=manifest_sha256)
    append_record(records_path, {
        "run_name": run_name, "run_dir": str(run_dir), "status": "done", "commit": commit, "image": image,
        "config_sha256": config_sha256(config), "manifest_sha256": manifest_sha256,
        "best_epoch": result.best_epoch, "best_val_auc": round(result.best_val_auc, 6),
    })
