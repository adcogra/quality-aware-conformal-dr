"""Turn confirmed duplicate pairs into patient groups for the partition freeze.

Rules, after the version 3 audit:

- Links only group patients (union-find: everything linked goes to one partition). They
  never remove images.
- Links are pairs of different EyePACS patients with at least `min_cells` cells and
  `min_inliers` inliers.
- Guard against chains of camera artefacts: a component with more than `max_patients`
  patients or more than `max_images` images is rebuilt from its links with at least
  `strict_cells` cells. Whatever still exceeds a limit is not merged; it is listed.

Writes the links for build_manifest.py (patient, group), a report, the sensitivity counts at
other thresholds, and a mosaic of the largest components with train and val images only.
"""

from __future__ import annotations

from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from PIL import Image, ImageDraw

from retdx.data.labels import QUALITY_ORDER
from retdx.engine.traceability import get_git_state, get_image_tag, require_traceable

LINK_KINDS = ("same_partition", "cross_partition")
COLUMNS = ["image_a", "image_b", "patient_a", "patient_b", "kind", "cells", "inliers"]


def _components(edges: pd.DataFrame) -> dict[str, str]:
    """Union-find over the patient edges; returns patient -> representative."""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for a, b in zip(edges["patient_a"], edges["patient_b"], strict=True):
        parent[find(a)] = find(b)
    return {node: find(node) for node in parent}


def _sizes(groups: dict[str, str], images_per_patient: pd.Series) -> pd.DataFrame:
    frame = pd.DataFrame({"patient": list(groups), "group": list(groups.values())})
    frame["images"] = frame["patient"].map(images_per_patient).fillna(0).astype(int)
    return frame.groupby("group").agg(patients=("patient", "size"), images=("images", "sum"))


@hydra.main(version_base=None, config_path="../configs", config_name="link_components")
def main(cfg: DictConfig) -> None:
    state = get_git_state()
    print(f"commit={state.commit} dirty={state.dirty} image={get_image_tag()}", flush=True)
    require_traceable(state, debug=cfg.debug)

    records = pd.read_csv(cfg.eyepacs_records, dtype={"quality": "string", "partition": "string"})
    records = records[records["status"] != "error"]
    records["patient"] = "e" + records["image"].str.split("_").str[0]
    images_per_patient = records.groupby("patient").size()

    pairs = pd.read_csv(cfg.candidate_pairs, usecols=COLUMNS)
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # Sensitivity: confirmed pairs per kind and the components they would make.
    rows = []
    for cells in cfg.sensitivity_cells:
        confirmed = pairs[(pairs["cells"] >= cells) & (pairs["inliers"] >= cfg.min_inliers)]
        row = {"min_cells": cells, "min_inliers": cfg.min_inliers}
        row |= {f"pairs_{kind}": int((confirmed["kind"] == kind).sum()) for kind in sorted(pairs["kind"].unique())}
        sizes = _sizes(_components(confirmed[confirmed["kind"].isin(LINK_KINDS)]), images_per_patient)
        row |= {"components": len(sizes), "linked_patients": int(sizes["patients"].sum()),
                "largest_patients": int(sizes["patients"].max()) if len(sizes) else 0,
                "largest_images": int(sizes["images"].max()) if len(sizes) else 0}
        rows.append(row)
    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(output / "sensitivity.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", None)
    print("sensitivity:")
    print(sensitivity.to_string(index=False))

    links = pairs[pairs["kind"].isin(LINK_KINDS) & (pairs["cells"] >= cfg.min_cells) & (pairs["inliers"] >= cfg.min_inliers)]
    groups = _components(links)
    sizes = _sizes(groups, images_per_patient)
    too_big = sizes[(sizes["patients"] > cfg.max_patients) | (sizes["images"] > cfg.max_images)].index
    print(f"components at {cfg.min_cells} cells: {len(sizes)}; over the limits: {len(too_big)}")

    final: dict[str, str] = {}
    flagged = []
    for patient, group in groups.items():
        if group not in set(too_big):
            final[patient] = group
    for group in too_big:
        members = {patient for patient, rep in groups.items() if rep == group}
        strict = links[links["patient_a"].isin(members) & links["patient_b"].isin(members) & (links["cells"] >= cfg.strict_cells)]
        sub = _components(strict)
        sub_sizes = _sizes(sub, images_per_patient)
        for sub_group, size in sub_sizes.iterrows():
            sub_members = [p for p, rep in sub.items() if rep == sub_group]
            if size["patients"] > cfg.max_patients or size["images"] > cfg.max_images:
                flagged.append({"original_group": group, "patients": int(size["patients"]), "images": int(size["images"]),
                                "members": " ".join(sorted(sub_members))})
            else:
                final.update({p: sub_group for p in sub_members})
        flagged.append({"original_group": group, "patients": len(members), "images": int(sizes.loc[group, "images"]),
                        "members": "rebuilt with strict links", "strict_links": len(strict)})
    flagged = pd.DataFrame(flagged)
    flagged.to_csv(output / "rule_affected_components.csv", index=False)

    final_frame = pd.DataFrame({"patient": list(final), "group": list(final.values())})
    final_frame = final_frame[final_frame.groupby("group")["patient"].transform("size") > 1]
    final_frame.sort_values(["group", "patient"]).to_csv(output / "duplicate_links.csv", index=False)
    final_sizes = _sizes(dict(zip(final_frame["patient"], final_frame["group"], strict=True)), images_per_patient)

    by_patient = records.drop_duplicates("patient").set_index("patient")
    quality_rank = records.assign(rank=records["quality"].map(QUALITY_ORDER)).groupby("patient")["rank"].max()
    names = {value: key for key, value in QUALITY_ORDER.items()}
    final_frame["partition"] = final_frame["patient"].map(by_patient["partition"])
    final_frame["worst_quality"] = final_frame["patient"].map(quality_rank).map(names).fillna("no_eyeq")

    report = [
        f"thresholds: cells >= {cfg.min_cells}, inliers >= {cfg.min_inliers}; strict rebuild at {cfg.strict_cells} cells",
        f"limits: at most {cfg.max_patients} patients and {cfg.max_images} images per component",
        f"final components: {len(final_sizes)}",
        f"patients merged: {int(final_sizes['patients'].sum())} (in groups of 2 or more)",
        f"component sizes (patients): {final_sizes['patients'].value_counts().sort_index().to_dict()}",
        f"component sizes (images): {final_sizes['images'].value_counts().sort_index().to_dict()}",
        f"largest: {int(final_sizes['patients'].max()) if len(final_sizes) else 0} patients, "
        f"{int(final_sizes['images'].max()) if len(final_sizes) else 0} images",
        f"components spanning partitions (proposal): {int((final_frame.groupby('group')['partition'].nunique() > 1).sum())}",
        f"components over the limits before the rule: {len(too_big)}; still over after it (not merged): "
        f"{int((flagged.get('members', pd.Series(dtype=str)) != 'rebuilt with strict links').sum()) if len(flagged) else 0}",
        "worst quality of merged patients: " + str(final_frame["worst_quality"].value_counts().to_dict()),
    ]
    if len(too_big):
        members =[p for p, rep in groups.items() if rep in set(too_big)]
        quality = pd.Series(members).map(quality_rank).map(names).fillna("no_eyeq").value_counts().to_dict()
        report.append(f"worst quality of patients in rule-affected components: {quality}")
    (output / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))

    # Mosaic: the largest final components, train and val images only (never test).
    largest = final_sizes.sort_values(["images", "patients"], ascending=False).head(cfg.mosaic_components).index
    thumb, per_row = 128, 12
    rows_img = []
    for group in largest:
        patients = final_frame.loc[final_frame["group"] == group, "patient"]
        shown = records[records["patient"].isin(patients) & records["partition"].isin(["train", "val"])]
        hidden = int(records["patient"].isin(patients).sum()) - len(shown)
        tile = Image.new("RGB", (per_row * thumb, thumb + 18), (255, 255, 255))
        draw = ImageDraw.Draw(tile)
        draw.text((4, 2), f"{group}: {len(patients)} patients, {len(shown)} shown, {hidden} hidden (other partitions)", fill=(0, 0, 0))
        for index, (name, path) in enumerate(zip(shown["image"].head(per_row), shown["destination"].head(per_row), strict=True)):
            with Image.open(path) as image:
                tile.paste(image.convert("RGB").resize((thumb, thumb)), (index * thumb, 18))
            draw.text((index * thumb + 2, 20), name, fill=(255, 255, 0))
        rows_img.append(tile)
    if rows_img:
        mosaic = Image.new("RGB", (per_row * thumb, sum(t.height for t in rows_img)), (255, 255, 255))
        offset = 0
        for tile in rows_img:
            mosaic.paste(tile, (0, offset))
            offset += tile.height
        mosaic.save(output / "largest_components_train_val.png")
        print(f"mosaic={output / 'largest_components_train_val.png'}")


if __name__ == "__main__":
    main()
