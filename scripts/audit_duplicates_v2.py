"""Duplicate audit, version 2: vessel neighbours, then keypoints with RANSAC.

Two modes:

- `mode=calibrate` (train only): positives are train images against an altered copy of
  themselves (recompression, rescaling, brightness, small rotation and shift); hard negatives
  are both eyes of one patient and the pairs of different patients that correlated most in
  the discarded version 1. Reports the match statistics, rates at candidate thresholds,
  stage-1 recall, and grids of the borderline pairs. The thresholds are then set by hand
  in the configuration.
- `mode=audit`: each image's `k` nearest neighbours by each stage-1 descriptor, plus the
  EyePACS/Messidor-2 pairs of version 1, are checked with keypoints. Confirmed pairs are
  classified as in version 1 and patients linked by them are grouped.

Stage 1 uses two descriptors and the union of their neighbours: the vessel map, and the
pooled features of an ImageNet-pretrained ConvNeXt-T, which tolerate the small shifts,
rotations and rescaling that break the vessel map. Descriptors of every image are cached in
the output folder.
"""

from __future__ import annotations

import io
import math
from multiprocessing import Pool
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from PIL import Image, ImageDraw, ImageEnhance

from retdx.data.preprocess import preprocess_image
from retdx.data.retina_match import Keypoints, keypoints, load_keypoints, match_inliers, vessel_descriptor
from retdx.engine.traceability import get_git_state, get_image_tag, require_traceable

KINDS = ("eyepacs_messidor2", "messidor2_messidor2", "same_patient", "same_partition", "cross_partition")


def _load(records: Path, dataset: str) -> pd.DataFrame:
    frame = pd.read_csv(records, dtype={"quality": "string", "partition": "string"})
    frame = frame[frame["status"] != "error"].copy()
    frame["dataset"] = dataset
    prefix = "e" if dataset == "eyepacs" else "m"
    names = frame["image"].astype(str)
    frame["patient"] = prefix + (names.str.split("_").str[0] if dataset == "eyepacs" else names)
    return frame[["image", "dataset", "patient", "partition", "quality", "status", "source", "destination"]]


def _describe(path: str) -> np.ndarray:
    with Image.open(path) as opened:
        return vessel_descriptor(opened).astype(np.float16)


def _vessel_descriptors(paths: list[str], workers: int) -> np.ndarray:
    with Pool(workers) as pool:
        return np.stack(pool.map(_describe, paths, chunksize=64))


class CnnEmbedder:
    """Unit-norm pooled features of an ImageNet-pretrained backbone, on CPU, at 224 px."""

    def __init__(self, backbone: str, threads: int, device: str = "cpu"):
        import timm

        torch.set_num_threads(threads)
        self.device = torch.device(device)
        self.model = timm.create_model(backbone, pretrained=True, num_classes=0).eval().to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.loader = ThreadPoolExecutor(max_workers=threads)

    @staticmethod
    def array(image: Image.Image) -> np.ndarray:
        return np.asarray(image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))

    @staticmethod
    def _read(path: str) -> np.ndarray:
        with Image.open(path) as opened:
            return CnnEmbedder.array(opened)

    @torch.inference_mode()
    def embed_arrays(self, arrays: list[np.ndarray]) -> np.ndarray:
        batch = torch.from_numpy(np.stack(arrays)).to(self.device).permute(0, 3, 1, 2).float() / 255
        features = self.model((batch - self.mean) / self.std)
        return torch.nn.functional.normalize(features.float(), dim=1).cpu().numpy().astype(np.float16)

    def embed_paths(self, paths: list[str], batch: int = 128) -> np.ndarray:
        out = []
        for start in range(0, len(paths), batch):
            arrays = list(self.loader.map(self._read, paths[start : start + batch]))
            out.append(self.embed_arrays(arrays))
            if (start // batch) % 100 == 0:
                print(f"cnn {start + len(arrays)}/{len(paths)}", flush=True)
        return np.concatenate(out)


def _cached(cache: Path, n: int, compute) -> np.ndarray:
    if cache.exists():
        values = np.load(cache)
        if len(values) == n:
            print(f"descriptors from cache {cache}", flush=True)
            return values
    values = compute()
    np.save(cache, values)
    print(f"descriptors computed: {cache.name} {values.shape}", flush=True)
    return values


def _descriptors(cfg: DictConfig, table: pd.DataFrame, output: Path) -> tuple[dict[str, np.ndarray], CnnEmbedder]:
    paths = table["destination"].tolist()
    embedder = CnnEmbedder(cfg.cnn_backbone, cfg.workers, cfg.device)
    values = {
        "vessel": _cached(output / "vessel_descriptors.npy", len(paths), lambda: _vessel_descriptors(paths, cfg.workers)),
        "cnn": _cached(output / "cnn_descriptors.npy", len(paths), lambda: embedder.embed_paths(paths)),
    }
    return values, embedder


def _kinds(table: pd.DataFrame, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    dataset = table["dataset"].to_numpy()
    patient = table["patient"].to_numpy()
    partition = table["partition"].astype(str).to_numpy()
    conditions = [
        dataset[first] != dataset[second],
        dataset[first] == "messidor2",
        patient[first] == patient[second],
        partition[first] == partition[second],
    ]
    return np.array(KINDS)[np.select(conditions, [0, 1, 2, 3], default=4)]


# ---------------------------------------------------------------- calibration


def _alter(image: Image.Image, rng: np.random.Generator) -> tuple[Image.Image, dict]:
    """A copy of the same photograph: what a duplicate in the dataset could look like."""
    params = {
        "brightness": float(rng.uniform(0.7, 1.3)),
        "scale": float(rng.uniform(0.85, 1.15)),
        "rotation": float(rng.uniform(-5, 5)),
        "shift_x": int(rng.integers(-15, 16)),
        "shift_y": int(rng.integers(-15, 16)),
        "quality": int(rng.integers(30, 71)),
    }
    size = image.width
    out = ImageEnhance.Brightness(image).enhance(params["brightness"])
    scaled = round(size * params["scale"])
    out = out.resize((scaled, scaled), Image.Resampling.BICUBIC).rotate(params["rotation"], Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size))
    offset = ((size - scaled) // 2 + params["shift_x"], (size - scaled) // 2 + params["shift_y"])
    canvas.paste(out, offset)
    buffer = io.BytesIO()
    canvas.save(buffer, "JPEG", quality=params["quality"])
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"), params


def _alter_raw(image: Image.Image, rng: np.random.Generator) -> tuple[Image.Image, dict]:
    """A copy of the original photograph as it could enter the dataset again: another
    resolution, exposure, framing, slight rotation and compression. It then goes through
    the same preprocessing as every image, which normalises the field of view."""
    params = {
        "brightness": float(rng.uniform(0.7, 1.3)),
        "scale": float(rng.uniform(0.5, 1.0)),
        "rotation": float(rng.uniform(-5, 5)),
        "margin": float(rng.uniform(0.0, 0.03)),
        "quality": int(rng.integers(30, 91)),
    }
    out = ImageEnhance.Brightness(image).enhance(params["brightness"])
    out = out.resize((round(out.width * params["scale"]), round(out.height * params["scale"])), Image.Resampling.BICUBIC)
    out = out.rotate(params["rotation"], Image.Resampling.BICUBIC)
    dx, dy = round(out.width * params["margin"]), round(out.height * params["margin"])
    out = out.crop((dx, dy, out.width - dx, out.height - dy))
    buffer = io.BytesIO()
    out.save(buffer, "JPEG", quality=params["quality"])
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"), params


def _positive(item: tuple[str, str, int, str]) -> dict:
    destination, source, seed, kind = item
    with Image.open(destination) as opened:
        original = opened.convert("RGB")
    rng = np.random.default_rng(seed)
    if kind == "positive":
        with Image.open(source) as opened:
            raw = opened.convert("RGB")
        altered, params = _alter_raw(raw, rng)
        copy = preprocess_image(altered, original.width)[0]
    else:
        copy, params = _alter(original, rng)
    result = match_inliers(keypoints(original), keypoints(copy))
    return {**vars(result), **params, "copy_vessel": vessel_descriptor(copy), "copy_cnn": CnnEmbedder.array(copy)}


def _pair(item: tuple[str, str]) -> dict:
    return vars(match_inliers(load_keypoints(item[0]), load_keypoints(item[1])))


def _calibrate(cfg: DictConfig, table: pd.DataFrame, descriptors: dict, embedder: CnnEmbedder, output: Path) -> None:
    rng = np.random.default_rng(cfg.seed)
    usable = table["status"] != "fallback_full"
    train = table[(table["partition"] == "train") & (table["dataset"] == "eyepacs") & usable]
    print(f"train images available={len(train)}", flush=True)

    # Two kinds of positives on the same train images: "positive", the original photograph
    # altered and preprocessed again (how a duplicate enters the dataset), and
    # "positive_stress", the preprocessed crop itself rescaled, shifted and rotated, which
    # the preprocessing would have undone. The first sets the thresholds.
    chosen = train.sample(cfg.calibration.positives, random_state=cfg.seed)
    kinds = ("positive", "positive_stress")
    seeds = rng.integers(0, 2**31, len(chosen)).tolist()
    items = [
        (destination, source, seed, kind)
        for kind in kinds
        for destination, source, seed in zip(chosen["destination"], chosen["source"], seeds, strict=True)
    ]
    with Pool(cfg.workers) as pool:
        positives = pool.map(_positive, items)

    # Stage-1 recall: is the original among the copy's k nearest neighbours, searching all
    # images as the audit does? Only train originals and their copies are involved.
    copies = {
        "vessel": np.stack([result.pop("copy_vessel") for result in positives]),
        "cnn": embedder.embed_arrays([result.pop("copy_cnn") for result in positives]),
    }
    position = torch.from_numpy(np.tile(np.array([table.index.get_loc(row) for row in chosen.index]), len(kinds)))
    ranks = {}
    for name, bank in descriptors.items():
        scores = torch.from_numpy(copies[name].astype(np.float32)) @ torch.from_numpy(bank.astype(np.float32)).T
        own = scores[torch.arange(len(position)), position]
        ranks[name] = ((scores > own[:, None]).sum(dim=1) + 1).numpy()
    positives = pd.DataFrame(positives).assign(
        type=np.repeat(kinds, len(chosen)), image_a=np.tile(chosen["image"].to_numpy(), len(kinds)),
        image_b="altered_copy", destination_a=np.tile(chosen["destination"].to_numpy(), len(kinds)), destination_b="",
        **{f"stage1_rank_{name}": rank for name, rank in ranks.items()},
    )

    both_eyes = train.groupby("patient").filter(lambda group: len(group) == 2)
    patients = rng.choice(both_eyes["patient"].unique(), min(cfg.calibration.same_patient, both_eyes["patient"].nunique()), replace=False)
    eyes = both_eyes[both_eyes["patient"].isin(patients)].sort_values(["patient", "image"])
    left, right = eyes.iloc[0::2], eyes.iloc[1::2]
    negatives = [
        pd.DataFrame({"type": "same_patient", "image_a": left["image"].to_numpy(), "image_b": right["image"].to_numpy(),
                      "destination_a": left["destination"].to_numpy(), "destination_b": right["destination"].to_numpy()})
    ]
    hard = pd.read_csv(cfg.hard_pairs_v1)
    hard = hard[(hard["kind"] != "same_patient") & (hard["partition_a"] == "train") & (hard["partition_b"] == "train")]
    hard = hard.sample(min(cfg.calibration.hard_pairs, len(hard)), random_state=cfg.seed)
    by_image = table.set_index("image")["destination"]
    negatives.append(
        pd.DataFrame({"type": "hard_v1", "image_a": hard["image_a"].to_numpy(), "image_b": hard["image_b"].to_numpy(),
                      "destination_a": by_image.loc[hard["image_a"]].to_numpy(),
                      "destination_b": by_image.loc[hard["image_b"]].to_numpy()})
    )
    if cfg.get("confirmed_v2"):
        # Version 2 confirmed different eyes through camera artefacts; a left and a right eye
        # of different patients cannot be one retina, so those train pairs are negatives.
        wrong = pd.read_csv(cfg.confirmed_v2)
        eye = lambda names: names.str.split("_").str[1]  # noqa: E731
        wrong = wrong[
            wrong["kind"].isin(["same_partition", "cross_partition"])
            & (wrong["partition_a"] == "train") & (wrong["partition_b"] == "train")
            & (eye(wrong["image_a"]) != eye(wrong["image_b"]))
        ]
        negatives.append(
            pd.DataFrame({"type": "left_right_v2", "image_a": wrong["image_a"].to_numpy(), "image_b": wrong["image_b"].to_numpy(),
                          "destination_a": wrong["destination_a"].to_numpy(), "destination_b": wrong["destination_b"].to_numpy()})
        )
    negatives = pd.concat(negatives, ignore_index=True)
    with Pool(cfg.workers) as pool:
        results = pool.map(_pair, list(zip(negatives["destination_a"], negatives["destination_b"], strict=True)), chunksize=8)
    negatives = pd.concat([negatives, pd.DataFrame(results)], axis=1)

    pairs = pd.concat([positives, negatives], ignore_index=True)
    pairs.to_csv(output / "calibration_pairs.csv", index=False)
    print(pairs.groupby("type")[["inliers", "cells", "matches"]].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).T.round(1).to_string())

    rows = []
    for cells in range(3, 16):
        for inliers in (10, 15, 20, 30, 40):
            confirmed = (pairs["cells"] >= cells) & (pairs["inliers"] >= inliers)
            row = {"min_cells": cells, "min_inliers": inliers}
            for kind, group in pairs.groupby("type"):
                row[f"confirmed_{kind}"] = confirmed[group.index].mean()
            rows.append(row)
    rates = pd.DataFrame(rows)
    rates.to_csv(output / "calibration_rates.csv", index=False)
    print(rates.round(4).to_string(index=False))
    for kind in kinds:
        subset = (positives["type"] == kind).to_numpy()
        for k in (1, 5, 10, 20, 50):
            line = " ".join(f"{name}={float((rank[subset] <= k).mean()):.3f}" for name, rank in ranks.items())
            union = float(np.mean(np.minimum(ranks["vessel"], ranks["cnn"])[subset] <= k))
            print(f"stage1 recall@{k} {kind}: {line} union={union:.3f}")

    hardest = negatives.sort_values(["cells", "inliers"], ascending=False).head(20)
    _grid(hardest, output / "calibration_hardest_negatives.png")
    weakest = positives[positives["type"] == "positive"].sort_values(["cells", "inliers"]).head(10)
    _grid(weakest.assign(destination_b=weakest["destination_a"]), output / "calibration_weakest_positives.png")


# ---------------------------------------------------------------- audit


# Keypoints of every image, computed once; forked workers read them without copying.
_BANK: dict[str, np.ndarray] = {}


def _keypoint_arrays(path: str) -> tuple[np.ndarray, np.ndarray]:
    found = load_keypoints(path)
    descriptors = found.descriptors if found.descriptors is not None else np.zeros((0, 32), np.uint8)
    return found.points, descriptors


def _build_bank(paths: list[str], workers: int) -> None:
    with Pool(workers) as pool:
        items = pool.map(_keypoint_arrays, paths, chunksize=64)
    counts = np.array([len(points) for points, _ in items])
    _BANK["offsets"] = np.concatenate([[0], np.cumsum(counts)])
    _BANK["points"] = np.concatenate([points for points, _ in items])
    _BANK["descriptors"] = np.concatenate([descriptors for _, descriptors in items])
    print(f"keypoints: {int(counts.sum())} in {len(paths)} images (median {int(np.median(counts))})", flush=True)


def _from_bank(index: int) -> Keypoints:
    start, stop = _BANK["offsets"][index], _BANK["offsets"][index + 1]
    descriptors = _BANK["descriptors"][start:stop] if stop > start else None
    return Keypoints(_BANK["points"][start:stop], descriptors)


def _match_chunk(chunk: np.ndarray) -> list[dict]:
    return [vars(match_inliers(_from_bank(a), _from_bank(b))) for a, b in chunk]


def _audit(cfg: DictConfig, table: pd.DataFrame, descriptors: dict, output: Path) -> None:
    if cfg.min_cells is None or cfg.min_inliers is None:
        raise ValueError("Set min_cells and min_inliers from the calibration first.")
    torch.set_num_threads(cfg.workers)
    first, second = [], []
    for name, values in descriptors.items():
        bank = torch.from_numpy(values.astype(np.float32))
        for start in range(0, len(bank), 4096):
            scores = bank[start : start + 4096] @ bank.T
            rows = torch.arange(start, min(start + 4096, len(bank)))
            scores[rows - start, rows] = -math.inf
            top = scores.topk(cfg.neighbours, dim=1).indices
            first.append(rows.repeat_interleave(cfg.neighbours).numpy())
            second.append(top.flatten().numpy())
        print(f"neighbours from {name} done", flush=True)
    first, second = np.concatenate(first), np.concatenate(second)

    # Version 1 EyePACS/Messidor-2 pairs are always checked.
    index = pd.Series(table.index.to_numpy(), index=table["image"].astype(str).to_numpy())
    v1 = pd.read_csv(cfg.eyepacs_messidor2_v1, dtype={"image_a": str, "image_b": str})
    first = np.concatenate([first, index.loc[v1["image_a"]].to_numpy()])
    second = np.concatenate([second, index.loc[v1["image_b"]].to_numpy()])
    pairs = np.unique(np.sort(np.stack([first, second], axis=1), axis=1), axis=0)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    print(f"candidate pairs={len(pairs)} (k={cfg.neighbours} per descriptor, union, plus {len(v1)} from version 1)", flush=True)

    _build_bank(table["destination"].tolist(), cfg.workers)
    chunks = np.array_split(pairs, max(len(pairs) // 2000, 1))
    results: list[dict] = []
    with Pool(cfg.workers) as pool:
        for done, batch in enumerate(pool.imap(_match_chunk, chunks), start=1):
            results.extend(batch)
            if done % 100 == 0:
                print(f"{len(results)}/{len(pairs)} pairs checked", flush=True)

    a = table.iloc[pairs[:, 0]].reset_index(drop=True).add_suffix("_a")
    b = table.iloc[pairs[:, 1]].reset_index(drop=True).add_suffix("_b")
    frame = pd.concat([a, b, pd.DataFrame(results)], axis=1)
    frame["kind"] = _kinds(table, pairs[:, 0], pairs[:, 1])
    frame["confirmed"] = (frame["cells"] >= cfg.min_cells) & (frame["inliers"] >= cfg.min_inliers)
    frame.to_csv(output / "candidate_pairs_v2.csv", index=False)
    confirmed = frame[frame["confirmed"]]
    confirmed.to_csv(output / "confirmed_pairs_v2.csv", index=False)

    print(f"thresholds: cells >= {cfg.min_cells}, inliers >= {cfg.min_inliers}")
    print(pd.crosstab(frame["kind"], frame["confirmed"]).to_string())
    crossing = confirmed[confirmed["kind"] == "cross_partition"]
    print("confirmed cross-partition pairs:")
    print(crossing.groupby(["partition_a", "partition_b"]).size().to_string() if len(crossing) else "none")
    v1_pairs = set(zip(v1["image_a"], v1["image_b"], strict=True))
    v1_rows = frame[[(x, y) in v1_pairs or (y, x) in v1_pairs for x, y in zip(frame["image_a"].astype(str), frame["image_b"].astype(str), strict=True)]]
    print(f"version-1 EyePACS/Messidor-2 pairs confirmed now: {int(v1_rows['confirmed'].sum())} of {len(v1_rows)}")

    links = confirmed[confirmed["kind"].isin(["same_partition", "cross_partition"])]
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for x, y in zip(links["patient_a"], links["patient_b"], strict=True):
        parent[find(x)] = find(y)
    linked = pd.DataFrame({"patient": list(parent)})
    linked["group"] = linked["patient"].map(find)
    partitions = table.drop_duplicates("patient").set_index("patient")["partition"]
    linked["partition"] = linked["patient"].map(partitions)
    linked["spans_partitions"] = linked["group"].map(linked.groupby("group")["partition"].nunique()) > 1
    linked.to_csv(output / "linked_patients_v2.csv", index=False)
    print(f"linked_patients={len(linked)} groups={linked['group'].nunique()} "
          f"spanning_partitions={linked.loc[linked['spans_partitions'], 'group'].nunique()}")
    if len(confirmed):
        shown = confirmed.sort_values("cells").head(cfg.grid_pairs)
        _grid(shown, output / "confirmed_pairs_grid.png")


def _grid(pairs: pd.DataFrame, path: Path, thumb: int = 200) -> None:
    sheet = Image.new("RGB", (2 * thumb + 10, max(len(pairs), 1) * (thumb + 16)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for row, pair in enumerate(pairs.itertuples()):
        y = row * (thumb + 16)
        for column, destination in enumerate((pair.destination_a, pair.destination_b)):
            with Image.open(destination) as image:
                sheet.paste(image.convert("RGB").resize((thumb, thumb)), (column * (thumb + 10), y + 16))
        draw.text((4, y + 2), f"{pair.image_a} | {pair.image_b} | inl={pair.inliers} cells={pair.cells}", fill=(0, 0, 0))
    sheet.save(path)


@hydra.main(version_base=None, config_path="../configs", config_name="audit_duplicates_v2")
def main(cfg: DictConfig) -> None:
    state = get_git_state()
    print(f"mode={cfg.mode} commit={state.commit} dirty={state.dirty} image={get_image_tag()}", flush=True)
    require_traceable(state, debug=cfg.debug)
    table = pd.concat(
        [_load(Path(cfg.eyepacs_records), "eyepacs"), _load(Path(cfg.messidor2_records), "messidor2")],
        ignore_index=True,
    )
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    descriptors, embedder = _descriptors(cfg, table, output)
    if cfg.mode == "calibrate":
        _calibrate(cfg, table, descriptors, embedder, output)
    elif cfg.mode == "audit":
        _audit(cfg, table, descriptors, output)
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")


if __name__ == "__main__":
    main()
