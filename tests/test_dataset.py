"""Tests for the dataset built on the frozen manifest."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from retdx.data.dataset import Augmentation, FundusDataset, ManifestMismatchError, load_table, sha256_of


@pytest.fixture
def files(tmp_path):
    rows, records = [], []
    for index, partition in enumerate(["train", "train", "val", "test", "reserved_p4", "calib_C"]):
        name = f"{index}_left"
        path = tmp_path / f"{name}.jpeg"
        Image.fromarray(np.full((64, 64, 3), 40 * index, dtype=np.uint8)).save(path)
        rows.append({"image": name, "patient": index, "partition": partition, "referable": index % 2,
                     "quality": ["Good", "Usable", "Reject", None, "Good", None][index]})
        records.append({"image": name, "destination": str(path), "status": "circle", "size": 64,
                        "field_top": 2, "field_bottom": 61, "field_left": 0, "field_right": 63})
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    pd.DataFrame(records).to_csv(tmp_path / "records.csv", index=False)
    return manifest, tmp_path / "records.csv"


def test_hash_mismatch_refuses_to_run(files):
    manifest, records = files
    with pytest.raises(ManifestMismatchError):
        load_table(manifest, records, "0" * 64, ("train",))


def test_sealed_partitions_need_the_phase4_flag(files):
    manifest, records = files
    digest = sha256_of(manifest)
    for sealed in ("test", "reserved_p4"):
        with pytest.raises(PermissionError):
            load_table(manifest, records, digest, ("train", sealed))
    table = load_table(manifest, records, digest, ("test",), phase4=True)
    assert set(table["partition"]) == {"test"}


def test_open_partitions_and_quality_index(files):
    manifest, records = files
    table = load_table(manifest, records, sha256_of(manifest), ("train", "val", "calib_C"))
    assert sorted(table["partition"]) == ["calib_C", "train", "train", "val"]
    assert dict(zip(table["image"], table["quality_index"], strict=True))["5_left"] == -1


def test_items_are_uint8_with_bands_only_without_augmentation(files):
    manifest, records = files
    table = load_table(manifest, records, sha256_of(manifest), ("train",))
    plain = FundusDataset(table, 32)[0]
    assert plain["image"].dtype.is_floating_point is False and plain["image"].shape == (3, 32, 32)
    assert plain["bands"].tolist() == [1, 30, 0, 32]
    augmented = FundusDataset(table, 32, Augmentation(), seed=1)[0]
    assert augmented["bands"].tolist() == [-1, -1, -1, -1]
