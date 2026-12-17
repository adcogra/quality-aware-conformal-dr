"""Table S20 (clinical assessment of retdeg): the script against the shipped aggregated counts."""

import csv
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "clinical_assessment"
_spec = importlib.util.spec_from_file_location("supp_table_s20", ROOT / "paper" / "supp_table_s20.py")
s20 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s20)


def test_counts_agree_with_the_separate_gradability_summary():
    counts = s20.read_counts(DATA)
    with open(DATA / "gradability_summary.csv", newline="", encoding="utf-8") as f:
        separate = {r["level"]: r for r in csv.DictReader(f)}
    for group, c in counts.items():
        assert c["gradable_yes"] == int(separate[group]["yes"])
        assert c["gradable_doubtful"] == int(separate[group]["doubtful"])
        assert c["gradable_no"] == int(separate[group]["no"])


def test_design_of_the_assessment():
    counts = s20.read_counts(DATA)
    assert [counts[g]["n"] for g in ("mild", "moderate", "severe")] == [10, 10, 10]
    assert [counts[g]["n"] for g in ("real_Good", "real_Usable", "real_Reject")] == [2, 2, 2]
    assert sum(c["n"] for c in counts.values()) == 36


def test_table_rows(tmp_path):
    rows = s20.table_s20(s20.read_counts(DATA))["clinical"].split("\n")
    assert rows[0] == "Simulated, mild & 10 & 10 (100.0) & 10 (100.0) & 0 (0.0) & 0 (0.0)\\\\"
    assert "Simulated, all & 30 & " in "\n".join(rows)
    assert "Real controls, all & 6 & " in "\n".join(rows)
    # The command line writes the same rows.
    out = tmp_path / "s20.json"
    import sys
    argv = sys.argv
    sys.argv = ["supp_table_s20.py", "--results", str(ROOT / "results"), "--output", str(out)]
    try:
        s20.main()
    finally:
        sys.argv = argv
    assert json.loads(out.read_text(encoding="utf-8"))["clinical"] == "\n".join(rows)


def test_inconsistent_counts_are_refused(tmp_path):
    folder = tmp_path / "clinical_assessment"
    shutil.copytree(DATA, folder)
    text = (folder / "assessment_summary.csv").read_text(encoding="utf-8")
    (folder / "assessment_summary.csv").write_text(text.replace("severe,10,10,0,4,2,4", "severe,10,10,0,5,2,4"), encoding="utf-8")
    with pytest.raises(ValueError):
        s20.read_counts(folder)
