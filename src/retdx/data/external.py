"""External test sets for the final evaluation: Messidor-2 with the adjudicated grades of Krause.

Messidor-2 is test data: it is refused unless `phase4=True`, like the sealed EyePACS
partitions. The 4 images graded as ungradable are excluded (preregistration/analysis_plan_P1.md,
section 0). There are no quality labels: strata come from the quality head of regime (c).
Bootstrap clusters are the connected components of "same patient" (the left/right pairs of
messidor-2.csv) and "internal duplicate" (pairs confirmed by the duplicate audit).

`as_external` gives any EyePACS table the same shape, so that the external path of the
evaluation can be rehearsed on train images without opening Messidor-2.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from retdx.data.dataset import FIELD_COLUMNS

EXPECTED_UNGRADABLE = 4


def components(nodes, edges) -> dict:
    """Connected components by union-find: node -> representative (the smallest member, as str)."""
    parent = {node: node for node in nodes}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for a, b in edges:
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                low, high = sorted((ra, rb), key=str)
                parent[high] = low
    return {node: find(node) for node in parent}


def _stem(name) -> str:
    return Path(str(name).strip()).stem


def load_candidate_pairs(path: str | Path) -> pd.DataFrame:
    """Pairs of the duplicate audit (candidate_pairs_v2.csv): images, datasets, partitions and match counts."""
    columns = ["image_a", "dataset_a", "partition_a", "image_b", "dataset_b", "partition_b", "inliers", "cells"]
    return pd.read_csv(path, usecols=columns, dtype={"image_a": str, "image_b": str, "partition_a": str, "partition_b": str})


def duplicate_pairs(pairs: pd.DataFrame, dataset: str, min_cells: int = 14, min_inliers: int = 20) -> list[tuple[str, str]]:
    """Image pairs within `dataset` that the duplicate audit confirms at the given thresholds."""
    keep = (pairs["dataset_a"] == dataset) & (pairs["dataset_b"] == dataset) & (pairs["cells"] >= min_cells)         & (pairs["inliers"] >= min_inliers)
    return [(_stem(a), _stem(b)) for a, b in zip(pairs.loc[keep, "image_a"], pairs.loc[keep, "image_b"], strict=True)]


def images_with_train_duplicate(pairs: pd.DataFrame, partition: str, min_cells: int, min_inliers: int = 20) -> set[str]:
    """EyePACS images of `partition` with a possible duplicate in train at the given thresholds."""
    strong = pairs[(pairs["dataset_a"] == "eyepacs") & (pairs["dataset_b"] == "eyepacs") & (pairs["cells"] >= min_cells)
                   & (pairs["inliers"] >= min_inliers)]
    forward = strong.loc[(strong["partition_a"] == partition) & (strong["partition_b"] == "train"), "image_a"]
    backward = strong.loc[(strong["partition_b"] == partition) & (strong["partition_a"] == "train"), "image_b"]
    return set(forward) | set(backward)


def load_messidor2(records: str | Path, grades: str | Path, eye_pairs: str | Path, duplicates: list[tuple[str, str]],
                   phase4: bool = False) -> pd.DataFrame:
    """Gradable Messidor-2 images with their crop, referable label (grade >= 2), patient and cluster.

    `duplicates` are the internal duplicate pairs (image stems). `duplicate_extra` marks one
    image of every duplicate component but the first, for the sensitivity analysis that keeps
    a single image of each.
    """
    if not phase4:
        raise PermissionError("Messidor-2 is test data: sealed until the final evaluation (phase4=True).")
    table = pd.read_csv(grades)
    table["image"] = table["image_id"].map(_stem)
    ungradable = int((table["adjudicated_gradable"] != 1).sum())
    if ungradable != EXPECTED_UNGRADABLE:
        raise ValueError(f"Expected {EXPECTED_UNGRADABLE} ungradable Messidor-2 images, found {ungradable}.")
    table = table[table["adjudicated_gradable"] == 1].copy()
    if table["adjudicated_dr_grade"].isna().any():
        raise ValueError("A gradable Messidor-2 image has no DR grade.")
    table["referable"] = (table["adjudicated_dr_grade"] >= 2).astype(int)
    crops = pd.read_csv(records, usecols=["image", "destination", "status", "size", *FIELD_COLUMNS])
    table = table.merge(crops, on="image", how="left", validate="one_to_one")
    if table["destination"].isna().any() or (table["status"] == "error").any():
        missing = table.loc[table["destination"].isna() | (table["status"] == "error"), "image"].head(5).tolist()
        raise ValueError(f"Messidor-2 images without a usable preprocessed crop, e.g. {missing}")

    eyes = pd.read_csv(eye_pairs, sep=";", header=0, names=["left", "right"], usecols=[0, 1], dtype=str)
    patient_edges = [(_stem(left), _stem(right)) for left, right in zip(eyes["left"], eyes["right"], strict=True)
                     if isinstance(left, str) and isinstance(right, str)]
    images = table["image"].tolist()
    patient = components(images, patient_edges)
    cluster = components(images, [*patient_edges, *duplicates])
    duplicate_group = components(images, duplicates)
    table["patient"] = ["m" + patient[i] for i in images]
    table["cluster"] = ["m" + cluster[i] for i in images]
    table["duplicate_extra"] = [duplicate_group[i] != i for i in images]
    table["quality"] = pd.array([pd.NA] * len(table), dtype="string")
    table["quality_index"] = -1
    return table[["image", "referable", "quality", "quality_index", "patient", "cluster", "duplicate_extra",
                  "destination", "status", "size", *FIELD_COLUMNS]].reset_index(drop=True)


def aptos2019_files(images_dir: str | Path, labels: str | Path) -> pd.DataFrame:
    """Every APTOS 2019 train image, for preprocessing (H4).

    APTOS is test data for H4 (analysis plan, section 7): only the file list is
    built here, from train.csv, and the labels are not read. Every id of train.csv must have
    exactly one PNG and every PNG an id, so that no image is dropped or added in silence.
    """
    ids = pd.read_csv(labels, usecols=["id_code"], dtype=str)["id_code"]
    if ids.duplicated().any():
        raise ValueError(f"Duplicated APTOS ids, e.g. {ids[ids.duplicated()].head(3).tolist()}")
    files = {path.stem: path for path in Path(images_dir).iterdir() if path.suffix.lower() == ".png"}
    missing, extra = sorted(set(ids) - set(files)), sorted(set(files) - set(ids))
    if missing or extra:
        raise ValueError(f"APTOS ids without image: {missing[:3]} ({len(missing)}); images without id: {extra[:3]} ({len(extra)})")
    order = sorted(ids)
    return pd.DataFrame({"image": order, "file": [files[i].name for i in order], "source": [str(files[i]) for i in order],
                         "quality": None, "partition": "external_test"})


def duplicate_components(images, links: pd.DataFrame, min_cells: int, min_inliers: int, strict_cells: int,
                         max_images: int) -> tuple[dict, list[dict]]:
    """Components of confirmed duplicate pairs within an external set without patient ids (APTOS).

    The rule against chains of the version 3 audit (scripts/link_components.py),
    with the image as the unit: a component with more than `max_images` images is rebuilt from
    its links with at least `strict_cells` cells, and whatever still exceeds the limit is not
    merged (its images stay alone) and is listed. Returns image -> component (the smallest image
    name; every image, linked or not) and the components the rule touched.
    """
    images = [str(i) for i in images]
    ok = links[(links["cells"] >= min_cells) & (links["inliers"] >= min_inliers)]
    edges = list(zip(ok["image_a"].astype(str), ok["image_b"].astype(str), strict=True))
    first = components(images, edges)
    sizes = pd.Series(first).value_counts()
    final = {image: rep for image, rep in first.items() if sizes[rep] <= max_images}
    flagged = []
    for rep in sizes[sizes > max_images].index:
        members = [image for image, r in first.items() if r == rep]
        strict = ok[ok["image_a"].astype(str).isin(members) & ok["image_b"].astype(str).isin(members) & (ok["cells"] >= strict_cells)]
        sub = components(members, list(zip(strict["image_a"].astype(str), strict["image_b"].astype(str), strict=True)))
        sub_sizes = pd.Series(sub).value_counts()
        for image, sub_rep in sub.items():
            final[image] = sub_rep if sub_sizes[sub_rep] <= max_images else image
        flagged.append({"original_component": rep, "images": len(members), "strict_links": len(strict),
                        "still_over_limit": [r for r, n in sub_sizes.items() if n > max_images]})
    return final, flagged


def load_aptos2019(records: str | Path, labels: str | Path, open_aptos: bool = False,
                   components: str | Path | None = None) -> pd.DataFrame:
    """APTOS 2019 train images with their crop and referable label (grade >= 2), for H4.

    Refused unless `open_aptos=True`, like the other test sets. Every image is kept, crop fallbacks included (the plan counts them, it does not drop
    them); an image without a usable crop stops the evaluation. There is no patient identifier:
    the cluster is the duplicate component of the APTOS audit (`components`, aptos_components.csv,
    which must list every image), or the image itself if no file is given.
    """
    if not open_aptos:
        raise PermissionError("APTOS 2019 is test data for H4: sealed until its evaluation (open_aptos=True).")
    table = pd.read_csv(labels, dtype={"id_code": str})
    if table["id_code"].duplicated().any() or table["diagnosis"].isna().any():
        raise ValueError("APTOS train.csv has duplicated ids or missing grades.")
    table = table.rename(columns={"id_code": "image"})
    table["referable"] = (table["diagnosis"].astype(int) >= 2).astype(int)
    crops = pd.read_csv(records, usecols=["image", "destination", "status", "size", *FIELD_COLUMNS], dtype={"image": str})
    table = table.merge(crops, on="image", how="left", validate="one_to_one")
    if table["destination"].isna().any() or (table["status"] == "error").any():
        missing = table.loc[table["destination"].isna() | (table["status"] == "error"), "image"].head(5).tolist()
        raise ValueError(f"APTOS images without a usable preprocessed crop, e.g. {missing}")
    table = table.sort_values("image").reset_index(drop=True)
    table["patient"] = "x" + table["image"]
    table["cluster"] = table["patient"]
    if components is not None:
        comp = pd.read_csv(components, dtype=str)
        mapping = dict(zip(comp["image"], comp["component"], strict=True))
        if set(mapping) != set(table["image"]):
            raise ValueError("The APTOS components file does not list exactly the APTOS images.")
        table["cluster"] = "x" + table["image"].map(mapping)
    table["duplicate_extra"] = False
    table["quality"] = pd.array([pd.NA] * len(table), dtype="string")
    table["quality_index"] = -1
    return table[["image", "diagnosis", "referable", "quality", "quality_index", "patient", "cluster", "duplicate_extra",
                  "destination", "status", "size", *FIELD_COLUMNS]]


def as_external(table: pd.DataFrame, n_patients: int, seed: int) -> pd.DataFrame:
    """A seeded sample of patients of an EyePACS table, shaped as an external set (no quality labels).

    Used to rehearse the external path on train images; the second image of every third
    patient is flagged `duplicate_extra`, so that the duplicate sensitivity path runs too.
    """
    patients = pd.Series(sorted(table["patient"].astype(str).unique()))
    chosen = set(patients.sample(n=min(n_patients, len(patients)), random_state=seed))
    out = table[table["patient"].astype(str).isin(chosen)].copy().reset_index(drop=True)
    out["patient"] = "x" + out["patient"].astype(str)
    out["cluster"] = out["patient"]
    order = out.groupby("patient").cumcount()
    rank = out["patient"].map({p: k for k, p in enumerate(sorted(out["patient"].unique()))})
    out["duplicate_extra"] = (order > 0) & (rank % 3 == 0)
    out["quality"] = pd.array([pd.NA] * len(out), dtype="string")
    out["quality_index"] = -1
    return out
