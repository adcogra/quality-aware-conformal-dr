"""Typed schema of the training configuration, checked at start-up.

A number written as text (as PyYAML did with 4e-05) or a value of the wrong type must stop a
run before it starts, never fail late or be converted silently. The resolved configuration is merged into this
structured schema, which enforces the types, and every leaf is checked for numbers written
as text.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from omegaconf import DictConfig, OmegaConf


@dataclass
class AugmentationSchema:
    horizontal_flip: bool
    vertical_flip: bool
    rotation_deg: float
    crop_scale: list[float]
    brightness: float
    contrast: float
    saturation: float


@dataclass
class RetdegSchema:
    config: str
    fraction: float
    level_mix: dict[str, float]
    exclude_families: list[str]


@dataclass
class DataSchema:
    manifest: str
    manifest_sha256: str
    records: str
    image_root: str | None
    partition_column: str
    train: str
    val: str


@dataclass
class TrainSchema:
    debug: bool
    experiment: str
    regime: str
    member: int
    mc_dropout: bool
    ensemble_seeds: list[int]
    mc_dropout_seed: int
    seed: int | None
    backbone: str
    pretrained: bool
    size: int
    epochs: int
    warmup_epochs: float
    batch_size: int
    workers: int
    lr: float
    weight_decay: float
    head_dropout: float
    mc_dropout_p: float
    quality_loss_weight: float
    augmentation: AugmentationSchema
    retdeg: RetdegSchema
    data: DataSchema
    job_success: bool
    output_dir: str
    records: str
    machine: dict = field(default_factory=dict)


def _numbers_as_text(node, where: str, found: list[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            _numbers_as_text(value, f"{where}.{key}", found)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _numbers_as_text(value, f"{where}[{index}]", found)
    elif isinstance(node, str):
        try:
            float(node)
        except ValueError:
            return
        found.append(f"{where}={node!r}")


def validate_train_config(cfg: DictConfig) -> None:
    """Raise if the training configuration has wrong types or numbers written as text."""
    resolved = OmegaConf.to_container(cfg, resolve=True)
    resolved.pop("hydra", None)
    found: list[str] = []
    _numbers_as_text({k: v for k, v in resolved.items() if k != "machine"}, "cfg", found)
    if found:
        raise ValueError(f"Numbers written as text in the configuration: {found}")
    schema = OmegaConf.structured(TrainSchema)
    try:
        OmegaConf.merge(schema, {k: v for k, v in resolved.items() if k in TrainSchema.__dataclass_fields__})
    except Exception as error:  # noqa: BLE001 - re-raised with context
        raise ValueError(f"The training configuration does not match its schema: {error}") from error
    if resolved["regime"] not in ("a", "b", "c"):
        raise ValueError(f"Unknown regime {resolved['regime']!r}")
    seeds = resolved["ensemble_seeds"]
    if len(seeds) != 5 or len(set(seeds)) != 5 or resolved["mc_dropout_seed"] in seeds:
        raise ValueError("ensemble_seeds must be five distinct seeds, and mc_dropout_seed a sixth one.")
    if not 0 <= resolved["member"] < len(seeds):
        raise ValueError(f"member must be 0-{len(seeds) - 1}, got {resolved['member']}")
