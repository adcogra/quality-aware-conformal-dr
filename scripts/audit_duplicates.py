"""Audit near-duplicate images before the partitions are frozen.

Reads the preprocessed EyePACS and Messidor-2 crops, finds candidate pairs by perceptual hash
and confirms them by thumbnail correlation (retdx.data.duplicates). Reports pairs by kind:
same patient, different patients in one partition, different partitions (a leak), and
EyePACS against Messidor-2 (the external test set). Patients linked by a confirmed pair are
joined into groups; a group spanning partitions must be resolved before freezing.

The correlation threshold is reviewed on a grid built only from pairs inside `train`, so no
evaluation image is looked at to choose it.
"""

from __future__ import annotations

from multiprocessing import Pool
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from PIL import Image, ImageDraw

from retdx.data.duplicates import FIELD, describe_file, iter_candidate_pairs
from retdx.engine.traceability import get_git_state, get_image_tag, require_traceable


def _load(records: Path, dataset: str) -> pd.DataFrame:
    frame = pd.read_csv(records, dtype={"quality": "string", "partition": "string"})
    frame = frame[frame["status"] != "error"].copy()
    frame["dataset"] = dataset
    if dataset == "eyepacs":
        frame["patient"] = "e" + frame["image"].str.split("_").str[0]
    else:
        # Messidor-2 patients are not needed: its pairs only matter against EyePACS.
        frame["patient"] = "m" + frame["image"].astype(str)
    return frame[["image", "dataset", "patient", "partition", "quality", "status", "destination"]]


KINDS = ("eyepacs_messidor2", "messidor2_messidor2", "same_patient", "same_partition", "cross_partition")


def _kind_codes(dataset, patient, partition, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Index into KINDS of each pair; the first matching condition wins."""
    conditions = [
        dataset[first] != dataset[second],
        dataset[first] == "messidor2",
        patient[first] == patient[second],
        partition[first] == partition[second],
    ]
    return np.select(conditions, [0, 1, 2, 3], default=4)


def _correlations(thumbs: np.ndarray, first: np.ndarray, second: np.ndarray, chunk: int = 50_000) -> np.ndarray:
    """Vectorised `correlation` over many pairs."""
    flat = thumbs[:, FIELD]
    out = np.empty(len(first), dtype=np.float32)
    for start in range(0, len(first), chunk):
        i, j = first[start : start + chunk], second[start : start + chunk]
        out[start : start + chunk] = (flat[i] * flat[j]).mean(axis=1)
    return out


def _groups(pairs: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Union-find over patients joined by confirmed EyePACS pairs."""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for a, b in zip(pairs["patient_a"], pairs["patient_b"], strict=True):
        parent[find(a)] = find(b)
    linked = pd.DataFrame({"patient": list(parent)})
    linked["group"] = linked["patient"].map(find)
    partitions = table.drop_duplicates("patient").set_index("patient")["partition"]
    linked["partition"] = linked["patient"].map(partitions)
    spread = linked.groupby("group")["partition"].nunique()
    linked["spans_partitions"] = linked["group"].map(spread) > 1
    return linked.sort_values(["group", "patient"])


def _pair_grid(pairs: pd.DataFrame, path: Path, thumb: int = 160) -> None:
    """Each row: image A, image B, with names, hash distance and correlation."""
    sheet = Image.new("RGB", (2 * thumb + 10, len(pairs) * (thumb + 16)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for row, pair in enumerate(pairs.itertuples()):
        y = row * (thumb + 16)
        for column, destination in enumerate((pair.destination_a, pair.destination_b)):
            with Image.open(destination) as image:
                sheet.paste(image.resize((thumb, thumb)), (column * (thumb + 10), y + 16))
        draw.text((4, y + 2), f"{pair.image_a} | {pair.image_b} | d={pair.hamming} r={pair.correlation:.3f}", fill=(0, 0, 0))
    sheet.save(path)


@hydra.main(version_base=None, config_path="../configs", config_name="audit_duplicates")
def main(cfg: DictConfig) -> None:
    state = get_git_state()
    print(f"commit={state.commit} dirty={state.dirty} image={get_image_tag()}", flush=True)
    require_traceable(state, debug=cfg.debug)

    table = pd.concat(
        [_load(Path(cfg.eyepacs_records), "eyepacs"), _load(Path(cfg.messidor2_records), "messidor2")],
        ignore_index=True,
    )
    print(f"images={len(table)} eyepacs={int((table['dataset'] == 'eyepacs').sum())}", flush=True)
    with Pool(cfg.workers) as pool:
        described = pool.map(describe_file, table["destination"], chunksize=64)
    hashes = np.array([h for h, _ in described], dtype=np.uint64)
    thumbs = np.stack([t for _, t in described])
    print("hashed", flush=True)

    # Fundus hashes crowd together, so candidates run to tens of millions: they are streamed,
    # counted by kind and correlation, and only pairs above `keep_correlation` are kept.
    dataset = table["dataset"].to_numpy()
    partition = table["partition"].astype(str).to_numpy()
    patient = pd.factorize(table["patient"])[0]
    edges = np.array([-1.0, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0001])
    counts = np.zeros((len(KINDS), len(edges) - 1), dtype=np.int64)
    kept, total = [], 0
    for first, second, hamming in iter_candidate_pairs(hashes, cfg.max_hamming):
        total += len(first)
        correlations = _correlations(thumbs, first, second)
        kinds = _kind_codes(dataset, patient, partition, first, second)
        bins = np.clip(np.searchsorted(edges, correlations, side="right") - 1, 0, len(edges) - 2)
        np.add.at(counts, (kinds, bins), 1)
        keep = correlations >= cfg.keep_correlation
        kept.append((first[keep], second[keep], hamming[keep], correlations[keep]))
    print(f"candidates={total} (hamming <= {cfg.max_hamming})", flush=True)
    first, second, hamming, correlations = (np.concatenate(column) for column in zip(*kept, strict=True))

    a = table.iloc[first].reset_index(drop=True).add_suffix("_a")
    b = table.iloc[second].reset_index(drop=True).add_suffix("_b")
    pairs = pd.concat([a, b], axis=1).assign(hamming=hamming, correlation=correlations)
    pairs["kind"] = np.array(KINDS)[_kind_codes(dataset, patient, partition, first, second)]
    pairs["confirmed"] = pairs["correlation"] >= cfg.min_correlation

    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(output / "pairs.csv", index=False)

    labels = [f"[{low:g}, {min(high, 1):g})" for low, high in zip(edges[:-1], edges[1:], strict=True)]
    histogram = pd.DataFrame(counts, index=KINDS, columns=labels)
    histogram.to_csv(output / "candidates_by_kind_and_correlation.csv")
    print("candidates by kind and correlation:")
    print(histogram.to_string())
    confirmed = pairs[pairs["confirmed"]]
    print(f"confirmed (r >= {cfg.min_correlation}):")
    print(confirmed["kind"].value_counts().to_string())

    eyepacs = confirmed[confirmed["kind"].isin(["same_partition", "cross_partition"])]
    groups = _groups(eyepacs, table)
    groups.to_csv(output / "linked_patients.csv", index=False)
    print(
        f"linked_patients={len(groups)} groups={groups['group'].nunique()} "
        f"spanning_partitions={groups.loc[groups['spans_partitions'], 'group'].nunique()}"
    )
    crossing = pairs[(pairs["kind"] == "cross_partition") & pairs["confirmed"]]
    print("confirmed cross-partition pairs by partitions:")
    print(crossing.groupby(["partition_a", "partition_b"]).size().to_string() if len(crossing) else "none")
    external = confirmed[confirmed["kind"] == "eyepacs_messidor2"]
    print(f"confirmed eyepacs-messidor2 pairs={len(external)}")

    # Threshold review: train-only pairs of different patients, spread over correlation.
    train = pairs[(pairs["kind"] == "same_partition") & (pairs["partition_a"] == "train")]
    shown = []
    for low, high in ((0.9, 0.95), (0.95, 0.98), (0.98, 0.99), (0.99, 1.0001)):
        band = train[(train["correlation"] >= low) & (train["correlation"] < high)]
        shown.append(band.sample(min(cfg.grid_pairs_per_band, len(band)), random_state=cfg.seed))
    shown = pd.concat(shown).sort_values("correlation")
    if len(shown):
        _pair_grid(shown, output / "train_pairs_grid.png")
        print(f"grid={output / 'train_pairs_grid.png'} pairs={len(shown)}")


if __name__ == "__main__":
    main()
