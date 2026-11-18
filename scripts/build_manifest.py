"""Print the partition proposal; write the manifests only when `freeze=true`.

With duplicate links, the referable prevalence per partition and quality stratum is compared
with the partitions without links, and changes of 1 point or more are flagged. On freeze, three files are written: the full manifest
and the debug manifest, which carry Kaggle labels and stay out of git, and a label-free
partition list (image, patient, partition, debug partition) for the repository.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from retdx.data.labels import build_label_table, eyeq_grade_disagreements
from retdx.data.splits import (
    apply_links,
    assign_partitions,
    check_no_patient_leakage,
    select_debug_subset,
    summarize_partitions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_links(path: Path) -> dict[int, int]:
    """Patient -> group from the duplicate audit's linked_patients.csv (EyePACS ids 'e<n>')."""
    linked = pd.read_csv(path)
    patient = linked["patient"].str.removeprefix("e").astype(int)
    group = linked["group"].str.removeprefix("e").astype(int)
    return dict(zip(patient, group, strict=True))


def _prevalence(table: pd.DataFrame) -> pd.DataFrame:
    strata = table.assign(stratum=table["quality"].fillna("no_eyeq"))
    grouped = strata.groupby(["partition", "stratum"])["referable"]
    return pd.DataFrame({"images": grouped.size(), "prevalence_pct": 100 * grouped.mean()})


def _compare_prevalence(before: pd.DataFrame, after: pd.DataFrame, limit: float) -> tuple[int, pd.DataFrame]:
    """Referable prevalence per partition and stratum, without and with the links.

    A cell is flagged only if it changes by more than `limit` points and by more than one
    standard error of the prevalence before the links. Returns the flags.
    """
    joined = _prevalence(before).add_suffix("_before").join(_prevalence(after).add_suffix("_after"), how="outer")
    joined["change_points"] = joined["prevalence_pct_after"] - joined["prevalence_pct_before"]
    p = joined["prevalence_pct_before"] / 100
    joined["se_points"] = 100 * np.sqrt(p * (1 - p) / joined["images_after"])
    print("referable prevalence (%) per partition and stratum, without -> with links:")
    print(joined.round(2).to_string())
    print(f"largest change: {joined['change_points'].abs().max():.2f} points (limit {limit} and 1 SE)")
    over = joined[(joined["change_points"].abs() > limit) & (joined["change_points"].abs() > joined["se_points"])]
    if len(over):
        print(f"PREVALENCE_CHANGE_OVER_LIMIT in {len(over)} cells:")
        print(over.round(2).to_string())
    return len(over), joined


def _movements(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Patients and images that changed partition, as origin -> destination tables."""
    changed = before["partition"] != after["partition"]
    moves = pd.DataFrame({"from": before.loc[changed, "partition"], "to": after.loc[changed, "partition"],
                          "patient": before.loc[changed, "patient"]})
    print(f"moved: {moves['patient'].nunique()} patients, {len(moves)} images")
    if len(moves):
        print("images, origin (rows) -> destination (columns):")
        print(pd.crosstab(moves["from"], moves["to"]).to_string())
        print("patients, origin (rows) -> destination (columns):")
        print(pd.crosstab(moves.drop_duplicates("patient")["from"], moves.drop_duplicates("patient")["to"]).to_string())
    return moves


RULE = """Partition freeze with duplicate links

1. Patients are first allocated without links (stratified by patient: worst quality, worst
   referable label and number of EyeQ-labelled eyes; seed 20261107).
2. Each linked component (version 3 audit: at least 14 cells and 20 inliers, rule against
   artefact chains, plus the approved four-patient exception) is moved to one partition;
   nobody else changes partition:
   - a component with a member in train goes to train;
   - otherwise to test only if more than half of its images were already in test;
   - otherwise to the partition with most of its images, never into test or reserved_p4
     from another partition (ties broken by the seed);
   - a component only in test and reserved_p4, without a test majority, goes to
     reserved_p4 (18 components of 2 patients and 4 images each at the freeze).
3. Links only group patients; no image is removed.
"""


def _write_report(folder: Path, before: pd.DataFrame, after: pd.DataFrame, links: dict, moves: pd.DataFrame,
                  prevalence: pd.DataFrame) -> None:
    """Supplementary material: the rule, origin -> destination moves and prevalence changes."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "rule.md").write_text(RULE, encoding="utf-8")
    pd.crosstab(moves["from"], moves["to"]).to_csv(folder / "moves_images.csv")
    unique = moves.drop_duplicates("patient")
    pd.crosstab(unique["from"], unique["to"]).to_csv(folder / "moves_patients.csv")
    prevalence.round(4).to_csv(folder / "prevalence_before_after.csv")
    component = before["patient"].map(links)
    in_test = set(component[before["partition"] == "test"].dropna())
    in_reserved = set(component[before["partition"] == "reserved_p4"].dropna())
    tie = sorted(group for group in in_test & in_reserved
                 if set(before.loc[component == group, "partition"]) == {"test", "reserved_p4"})
    rows = before[component.isin(tie)].assign(component=component, to=after["partition"])
    rows[["component", "patient", "image", "partition", "to"]].rename(columns={"partition": "from"}).to_csv(
        folder / "test_reserved_ties.csv", index=False)
    print(f"report={folder} ties_test_reserved={len(tie)}")


@hydra.main(version_base=None, config_path="../configs", config_name="build_manifest")
def main(cfg: DictConfig) -> None:
    table = build_label_table(REPO_ROOT / cfg.labels_dir)
    print(f"images={len(table)} patients={table['patient'].nunique()}")
    print("EyeQ grade disagreements:")
    print(eyeq_grade_disagreements(table).to_string(index=False))

    links = _load_links(REPO_ROOT / cfg.links_path) if cfg.links_path else {}
    print(f"linked patients={len(links)} groups={len(set(links.values()))}")
    unlinked = assign_partitions(table, cfg.eyeq_fractions, cfg.other_fractions, cfg.seed)
    table, unresolved = apply_links(unlinked, links, cfg.seed)
    check_no_patient_leakage(table)
    if unresolved:
        print(f"UNRESOLVED_COMPONENTS (left split, not moved): {len(unresolved)}")
        rows = table[table["patient"].map(links).isin(unresolved)]
        detail = rows.assign(component=rows["patient"].map(links)).groupby(["component", "partition"]).agg(
            patients=("patient", "nunique"), images=("image", "size"))
        print(detail.to_string())
    groups = table["patient"].map(links).dropna()
    spread = table.loc[groups.index].groupby(groups)["partition"].nunique()
    split = set(spread[spread > 1].index) - set(unresolved)
    if split:
        raise ValueError(f"Linked components split across partitions: {sorted(split)[:10]}")
    debug = select_debug_subset(table, cfg.debug_images, cfg.seed)
    if links:
        moves = _movements(unlinked, table)
        flags, prevalence = _compare_prevalence(unlinked, table, cfg.max_prevalence_change_points)
        if (flags or unresolved) and cfg.freeze:
            raise SystemExit("Not frozen: prevalence change over the limit or unresolved components.")

    pd.set_option("display.width", 200, "display.max_columns", None)
    print(summarize_partitions(table).to_string(index=False))
    print(f"debug images={len(debug)} patients={debug['patient'].nunique()}")
    print(debug.groupby("debug_partition").agg(images=("image", "size"), referable=("referable", "sum")))
    print(debug["quality"].value_counts(dropna=False).to_string())

    if not cfg.freeze:
        print("Proposal only: nothing written (freeze=false).")
        return
    partitions = table[["image", "patient", "partition"]].merge(
        debug[["image", "debug_partition"]], on="image", how="left", validate="one_to_one"
    )
    outputs = ((table, cfg.manifest_path), (debug, cfg.debug_manifest_path), (partitions, cfg.partitions_path))
    for frame, relative in outputs:
        path = REPO_ROOT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, lineterminator="\n")
        print(f"{path} rows={len(frame)} sha256={hashlib.sha256(path.read_bytes()).hexdigest()}")
    if links and cfg.report_dir:
        _write_report(Path(cfg.report_dir), unlinked, table, links, moves, prevalence)


if __name__ == "__main__":
    main()
