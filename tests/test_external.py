"""External test set loader (Messidor-2) on synthetic files: no real Messidor-2 data is read."""

import pandas as pd
import pytest

from retdx.data.external import (aptos2019_files, as_external, components, duplicate_pairs, images_with_train_duplicate, load_candidate_pairs,
                                 load_messidor2)

FIELDS = {"status": "circle", "size": 512, "field_top": 0, "field_bottom": 511, "field_left": 0, "field_right": 511}


def write_messidor(tmp_path, ungradable=4):
    names = [f"img{k:02d}" for k in range(12)]
    grades = pd.DataFrame({"image_id": [f"{n}.png" for n in names], "adjudicated_dr_grade": [0, 1, 2, 3, 4, 0, 1, 2, 0, 0, 0, 0],
                           "adjudicated_dme": 0, "adjudicated_gradable": [1] * 8 + [0] * ungradable + [1] * (4 - ungradable)})
    grades.to_csv(tmp_path / "grades.csv", index=False)
    pd.DataFrame({"image": names, "destination": [f"/x/{n}.jpeg" for n in names], **FIELDS}).to_csv(tmp_path / "records.csv", index=False)
    # Header with a trailing space and mixed extensions, as in the real messidor-2.csv.
    (tmp_path / "pairs.csv").write_text("left;right \nimg00.png;img01.png\nimg02.JPG;img03.JPG\nimg04.png;img05.png\n", encoding="utf-8")
    return tmp_path / "records.csv", tmp_path / "grades.csv", tmp_path / "pairs.csv"


def test_messidor2_is_sealed_without_phase4(tmp_path):
    with pytest.raises(PermissionError):
        load_messidor2(*write_messidor(tmp_path), duplicates=[])


def test_messidor2_excludes_the_ungradable_and_builds_clusters(tmp_path):
    table = load_messidor2(*write_messidor(tmp_path), duplicates=[("img01", "img02"), ("img06", "img07")], phase4=True)
    assert len(table) == 8 and set(table["image"]) == {f"img{k:02d}" for k in range(8)}
    assert table.set_index("image")["referable"].to_dict() == {"img00": 0, "img01": 0, "img02": 1, "img03": 1, "img04": 1,
                                                               "img05": 0, "img06": 0, "img07": 1}
    by_image = table.set_index("image")
    # Patients are the left/right pairs; clusters also join patients linked by a duplicate.
    assert by_image.loc["img00", "patient"] == by_image.loc["img01", "patient"] != by_image.loc["img02", "patient"]
    assert by_image.loc[["img00", "img01", "img02", "img03"], "cluster"].nunique() == 1
    assert by_image.loc["img04", "cluster"] == by_image.loc["img05", "cluster"] != by_image.loc["img00", "cluster"]
    assert by_image.loc["img06", "cluster"] == by_image.loc["img07", "cluster"]
    # One image of every duplicate pair is flagged for the sensitivity analysis.
    assert by_image["duplicate_extra"].sum() == 2 and by_image.loc["img02", "duplicate_extra"] and by_image.loc["img07", "duplicate_extra"]
    assert table["quality"].isna().all() and (table["quality_index"] == -1).all()


def test_messidor2_refuses_an_unexpected_number_of_ungradable_images(tmp_path):
    with pytest.raises(ValueError, match="ungradable"):
        load_messidor2(*write_messidor(tmp_path, ungradable=3), duplicates=[], phase4=True)


def test_messidor2_refuses_images_without_crop(tmp_path):
    records, grades, pairs = write_messidor(tmp_path)
    crops = pd.read_csv(records)
    crops[crops["image"] != "img03"].to_csv(records, index=False)
    with pytest.raises(ValueError, match="crop"):
        load_messidor2(records, grades, pairs, duplicates=[], phase4=True)


def test_components_and_duplicate_pair_filters(tmp_path):
    assert components(["a", "b", "c", "d"], [("a", "b"), ("b", "c"), ("x", "d")]) == {"a": "a", "b": "a", "c": "a", "d": "d"}
    rows = [("m1.png", "messidor2", "external_test", "m2.png", "messidor2", "external_test", 25, 15),
            ("m1.png", "messidor2", "external_test", "m3.png", "messidor2", "external_test", 25, 13),   # too few cells
            ("10_left", "eyepacs", "val", "20_left", "eyepacs", "train", 30, 12),
            ("30_left", "eyepacs", "train", "40_right", "eyepacs", "val", 30, 16),
            ("50_left", "eyepacs", "val", "60_left", "eyepacs", "test", 30, 16),                        # not with train
            ("70_left", "eyepacs", "val", "80_left", "eyepacs", "train", 10, 16)]                       # too few inliers
    columns = ["image_a", "dataset_a", "partition_a", "image_b", "dataset_b", "partition_b", "inliers", "cells"]
    pd.DataFrame(rows, columns=columns).assign(extra=1).to_csv(tmp_path / "pairs.csv", index=False)
    pairs = load_candidate_pairs(tmp_path / "pairs.csv")
    assert duplicate_pairs(pairs, "messidor2") == [("m1", "m2")]
    assert images_with_train_duplicate(pairs, "val", 12) == {"10_left", "40_right"}
    assert images_with_train_duplicate(pairs, "val", 16) == {"40_right"}


def test_as_external_drops_quality_and_keeps_patients_together():
    table = pd.DataFrame({"image": [f"{p}_{eye}" for p in range(30) for eye in ("left", "right")],
                          "patient": [p for p in range(30) for _ in range(2)], "quality": "Good", "quality_index": 0, "referable": 0})
    out = as_external(table, 9, seed=1)
    assert len(out) == 18 and out["patient"].nunique() == 9 and (out.groupby("patient").size() == 2).all()
    assert out["quality"].isna().all() and (out["quality_index"] == -1).all() and (out["cluster"] == out["patient"]).all()
    assert out["duplicate_extra"].sum() == 3
    assert as_external(table, 9, seed=1)["image"].tolist() == out["image"].tolist()


def write_aptos(tmp_path, ids, files):
    images = tmp_path / "train_images"
    images.mkdir()
    for name in files:
        (images / name).write_bytes(b"")
    pd.DataFrame({"id_code": ids, "diagnosis": [0] * len(ids)}).to_csv(tmp_path / "train.csv", index=False)
    return images, tmp_path / "train.csv"


def test_aptos2019_files_lists_every_id_once(tmp_path):
    table = aptos2019_files(*write_aptos(tmp_path, ["b2", "a1", "c3"], ["a1.png", "b2.png", "c3.png", "notes.txt"]))
    assert table["image"].tolist() == ["a1", "b2", "c3"]
    assert set(table["partition"]) == {"external_test"}
    assert "diagnosis" not in table.columns


@pytest.mark.parametrize(("ids", "files"), [(["a1", "b2"], ["a1.png"]), (["a1"], ["a1.png", "b2.png"]), (["a1", "a1"], ["a1.png"])])
def test_aptos2019_files_refuses_missing_extra_or_duplicated(tmp_path, ids, files):
    with pytest.raises(ValueError):
        aptos2019_files(*write_aptos(tmp_path, ids, files))


def test_duplicate_components_with_the_rule_against_chains():
    from retdx.data.external import duplicate_components

    # a-b (strong), c-d-e-f chained by weak links (14 cells) plus one strong link e-f; g alone.
    links = pd.DataFrame({"image_a": ["a", "c", "d", "e", "x"], "image_b": ["b", "d", "e", "f", "y"],
                          "cells": [20, 14, 14, 18, 13], "inliers": [30, 25, 25, 30, 40]})
    images = ["a", "b", "c", "d", "e", "f", "g"]
    groups, flagged = duplicate_components(images, links, min_cells=14, min_inliers=20, strict_cells=16, max_images=3)
    assert groups["a"] == groups["b"] == "a"
    # c-d-e-f has 4 images > 3: rebuilt with links of 16 cells or more, only e-f survives.
    assert groups["e"] == groups["f"] == "e"
    assert groups["c"] == "c" and groups["d"] == "d" and groups["g"] == "g"
    assert len(flagged) == 1 and flagged[0]["images"] == 4
    assert set(groups) == set(images)  # x-y is below 14 cells and not in the image list
    loose, _ = duplicate_components(images, links, 14, 20, 16, max_images=12)
    assert loose["c"] == loose["d"] == loose["e"] == loose["f"]
