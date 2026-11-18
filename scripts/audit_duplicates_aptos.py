"""Duplicate audit of APTOS 2019, within APTOS and against EyePACS train (H4 amendment).

Run after the internal test set was opened and before APTOS was opened for H4. Images only: no label
and no prediction is read. The method is the version 3 audit unchanged (scripts/audit_duplicates_v2.py,
whose functions are imported as they are): stage 1, the `neighbours` nearest images by the
vessel descriptor and by the ConvNeXt-T descriptor, over the bank EyePACS train + APTOS, keeping
the pairs that involve an APTOS image; stage 2, ORB keypoints of the vessel map with RANSAC;
confirmed at >= 14 cells and >= 20 inliers. The EyePACS descriptors come from the version 3
cache (same images, same order), and are recomputed if the cache does not match.

Components within APTOS follow the rule against chains (retdx.data.external.duplicate_components)
with the image as the unit, because APTOS has no patient ids. No image grid is written: APTOS
images are not looked at.
"""

from __future__ import annotations

import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_duplicates_v2 as v3  # noqa: E402  (version 3 audit, imported unchanged)

from retdx.data.dataset import load_table  # noqa: E402
from retdx.data.external import aptos2019_files, duplicate_components  # noqa: E402
from retdx.engine.traceability import get_git_state, get_image_tag, require_traceable  # noqa: E402


def _eyepacs_descriptors(cfg: DictConfig, train: pd.DataFrame) -> dict[str, np.ndarray]:
    """Descriptors of the EyePACS train images, from the version 3 cache when it matches."""
    v3_table = pd.concat([v3._load(Path(cfg.eyepacs_records), "eyepacs"), v3._load(Path(cfg.messidor2_records), "messidor2")],
                         ignore_index=True)
    position = pd.Series(np.arange(len(v3_table)), index=v3_table["dataset"] + "/" + v3_table["image"].astype(str))
    rows = position.loc["eyepacs/" + train["image"].astype(str)].to_numpy()
    out = {}
    for name in ("vessel", "cnn"):
        cache = Path(cfg.v3_dir) / f"{name}_descriptors.npy"
        values = np.load(cache, mmap_mode="r") if cache.exists() else None
        if values is None or len(values) != len(v3_table):
            raise ValueError(f"version 3 cache {cache} missing or for another table")
        out[name] = np.asarray(values[rows])
        print(f"EyePACS train {name} descriptors from the version 3 cache: {out[name].shape}", flush=True)
    return out


@hydra.main(version_base=None, config_path="../configs", config_name="audit_duplicates_aptos")
def main(cfg: DictConfig) -> None:
    state = get_git_state()
    print(f"commit={state.commit} dirty={state.dirty} image={get_image_tag()}", flush=True)
    require_traceable(state, debug=cfg.debug)
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    common = {"manifest": cfg.data.manifest, "records": cfg.data.records, "expected_sha256": cfg.data.manifest_sha256,
              "image_root": cfg.data.image_root, "partition_column": cfg.data.partition_column}
    train = load_table(partitions=("train",), **common).reset_index(drop=True)
    aptos = aptos2019_files(Path(cfg.aptos_images_dir), Path(cfg.aptos_labels))
    crops = pd.read_csv(cfg.aptos_records, usecols=["image", "destination", "status"], dtype={"image": str})
    aptos = aptos[["image"]].merge(crops, on="image", how="left", validate="one_to_one")
    if aptos["destination"].isna().any() or (aptos["status"] == "error").any():
        raise ValueError("APTOS images without a usable crop")
    table = pd.concat([train[["image", "destination"]].assign(dataset="eyepacs_train"),
                       aptos[["image", "destination"]].assign(dataset="aptos2019")], ignore_index=True)
    is_aptos = (table["dataset"] == "aptos2019").to_numpy()
    print(f"bank: EyePACS train {int((~is_aptos).sum())}, APTOS {int(is_aptos.sum())}", flush=True)

    eyepacs = _eyepacs_descriptors(cfg, train)
    paths = aptos["destination"].tolist()
    embedder = v3.CnnEmbedder(cfg.cnn_backbone, cfg.workers, cfg.device)
    aptos_desc = {"vessel": v3._cached(output / "aptos_vessel_descriptors.npy", len(paths), lambda: v3._vessel_descriptors(paths, cfg.workers)),
                  "cnn": v3._cached(output / "aptos_cnn_descriptors.npy", len(paths), lambda: embedder.embed_paths(paths))}

    # Stage 1 as in version 3: k neighbours of every image of the bank, by each descriptor; the
    # pairs that involve an APTOS image are kept (both directions).
    torch.set_num_threads(cfg.workers)
    first, second = [], []
    for name in ("vessel", "cnn"):
        bank = torch.from_numpy(np.concatenate([eyepacs[name], aptos_desc[name]]).astype(np.float32))
        for start in range(0, len(bank), 4096):
            scores = bank[start : start + 4096] @ bank.T
            rows = torch.arange(start, min(start + 4096, len(bank)))
            scores[rows - start, rows] = -math.inf
            top = scores.topk(cfg.neighbours, dim=1).indices
            a, b = rows.repeat_interleave(cfg.neighbours).numpy(), top.flatten().numpy()
            keep = is_aptos[a] | is_aptos[b]
            first.append(a[keep])
            second.append(b[keep])
        print(f"neighbours from {name} done", flush=True)
    pairs = np.unique(np.sort(np.stack([np.concatenate(first), np.concatenate(second)], axis=1), axis=1), axis=0)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    print(f"candidate pairs={len(pairs)} (k={cfg.neighbours} per descriptor, union)", flush=True)

    # Stage 2: keypoints only of the images in a candidate pair.
    used = np.unique(pairs)
    local = {int(g): k for k, g in enumerate(used)}
    v3._build_bank(table["destination"].iloc[used].tolist(), cfg.workers)
    local_pairs = np.vectorize(local.get)(pairs)
    chunks = np.array_split(local_pairs, max(len(local_pairs) // 2000, 1))
    results: list[dict] = []
    with Pool(cfg.workers) as pool:
        for batch in pool.imap(v3._match_chunk, chunks):
            results.extend(batch)
    frame = pd.concat([table.iloc[pairs[:, 0]].reset_index(drop=True).add_suffix("_a"),
                       table.iloc[pairs[:, 1]].reset_index(drop=True).add_suffix("_b"), pd.DataFrame(results)], axis=1)
    frame["kind"] = np.where(frame["dataset_a"] == frame["dataset_b"], "aptos_aptos", "aptos_eyepacs_train")
    frame["confirmed"] = (frame["cells"] >= cfg.min_cells) & (frame["inliers"] >= cfg.min_inliers)
    frame.drop(columns=["destination_a", "destination_b"]).to_csv(output / "candidate_pairs.csv", index=False)
    confirmed = frame[frame["confirmed"]]
    confirmed.drop(columns=["destination_a", "destination_b"]).to_csv(output / "confirmed_pairs.csv", index=False)

    within = confirmed[confirmed["kind"] == "aptos_aptos"]
    groups, flagged = duplicate_components(aptos["image"], within, cfg.min_cells, cfg.min_inliers, cfg.strict_cells, cfg.max_images)
    comp = pd.DataFrame({"image": list(groups), "component": list(groups.values())}).sort_values("image")
    comp.to_csv(output / "aptos_components.csv", index=False)
    sizes = comp["component"].value_counts()
    before = duplicate_components(aptos["image"], within, cfg.min_cells, cfg.min_inliers, cfg.strict_cells, 10**9)[0]
    sizes_before = pd.Series(before).value_counts()
    sensitivity = []
    for cells in cfg.sensitivity_cells:
        g, _ = duplicate_components(aptos["image"], frame[frame["kind"] == "aptos_aptos"], cells, cfg.min_inliers, cfg.strict_cells, 10**9)
        s = pd.Series(g).value_counts()
        sensitivity.append({"min_cells": cells, "pairs_aptos_aptos": int(((frame["kind"] == "aptos_aptos") & (frame["cells"] >= cells)
                                                                          & (frame["inliers"] >= cfg.min_inliers)).sum()),
                            "pairs_aptos_eyepacs_train": int(((frame["kind"] == "aptos_eyepacs_train") & (frame["cells"] >= cells)
                                                              & (frame["inliers"] >= cfg.min_inliers)).sum()),
                            "components_2plus": int((s > 1).sum()), "largest": int(s.max())})
    report = {
        "thresholds": {"min_cells": cfg.min_cells, "min_inliers": cfg.min_inliers, "strict_cells": cfg.strict_cells,
                       "max_images": cfg.max_images, "neighbours": cfg.neighbours},
        "bank": {"eyepacs_train": int((~is_aptos).sum()), "aptos": int(is_aptos.sum())},
        "candidate_pairs": {k: int(v) for k, v in frame["kind"].value_counts().items()},
        "confirmed_pairs": {k: int(v) for k, v in confirmed["kind"].value_counts().items()},
        "aptos_eyepacs_train_links": int((confirmed["kind"] == "aptos_eyepacs_train").sum()),
        "components_before_rule": {"with_2_or_more_images": int((sizes_before > 1).sum()), "largest": int(sizes_before.max()),
                                   "sizes": {str(k): int(v) for k, v in sizes_before[sizes_before > 1].value_counts().sort_index().items()}},
        "components": {"total_clusters": int(len(sizes)), "with_2_or_more_images": int((sizes > 1).sum()),
                       "images_in_them": int(sizes[sizes > 1].sum()), "largest": int(sizes.max()),
                       "sizes": {str(k): int(v) for k, v in sizes[sizes > 1].value_counts().sort_index().items()}},
        "rule_affected": flagged,
        "sensitivity": sensitivity,
        "commit": state.commit, "image_tag": get_image_tag(),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
