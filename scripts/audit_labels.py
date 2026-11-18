"""Audit the label sources: Kaggle train and test, EyeQ, and Messidor-2 grades.

Applies the acceptance criteria for the Kaggle test solution: full coverage of the
test images and exact agreement with EyeQ. Exits with status 1 if a criterion fails.

Usage: audit_labels.py <labels_dir> <messidor_pairs_csv_or_dash>
"""

from __future__ import annotations

import collections
import csv
import re
import sys
from pathlib import Path

EXPECTED_TEST_IMAGES = 53576
QUALITY_NAMES = {"0": "Good", "1": "Usable", "2": "Reject"}
EYE_NAME = re.compile(r"^(\d+)_(left|right)$")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def stem(name: str) -> str:
    return name.removesuffix(".jpeg").removesuffix(".jpg").removesuffix(".png")


def referable_rate(rows: list[tuple[str, str]]) -> str:
    """Format the share of grades >= 2 among (quality, grade) rows."""
    positives = sum(int(grade) >= 2 for _, grade in rows)
    return f"{positives}/{len(rows)} = {positives / len(rows):.4f}"


def main() -> int:
    labels_dir = Path(sys.argv[1])
    failures: list[str] = []

    train = {stem(r["image"]): r["level"] for r in read_rows(labels_dir / "trainLabels.csv")}
    solution_rows = read_rows(labels_dir / "retinopathy_solution.csv")
    solution = {stem(r["image"]): r["level"] for r in solution_rows}
    print(f"kaggle_train={len(train)} kaggle_solution_rows={len(solution_rows)} unique={len(solution)}")
    print(f"solution_columns={list(solution_rows[0])}")
    print(f"solution_usage={dict(collections.Counter(r.get('Usage', '?') for r in solution_rows))}")
    print(f"train_solution_overlap={len(set(train) & set(solution))}")
    if len(solution) != EXPECTED_TEST_IMAGES:
        failures.append(f"solution covers {len(solution)} images, expected {EXPECTED_TEST_IMAGES}")

    all_grades = {**train, **solution}
    print(f"grade_distribution={dict(sorted(collections.Counter(all_grades.values()).items()))}")
    bad_names = [name for name in all_grades if not EYE_NAME.match(name)]
    print(f"names_not_matching_patient_pattern={len(bad_names)} examples={bad_names[:5]}")

    patients = collections.defaultdict(set)
    for name in all_grades:
        match = EYE_NAME.match(name)
        if match:
            patients[match[1]].add(match[2])
    print(f"patients={len(patients)} eyes_per_patient={dict(collections.Counter(len(v) for v in patients.values()))}")
    train_ids = {EYE_NAME.match(n)[1] for n in train if EYE_NAME.match(n)}
    test_ids = {EYE_NAME.match(n)[1] for n in solution if EYE_NAME.match(n)}
    print(f"patients_in_both_kaggle_train_and_test={len(train_ids & test_ids)}")

    eyeq: dict[str, tuple[str, str, str]] = {}
    duplicated = 0
    for split in ("train", "test"):
        rows = read_rows(labels_dir / f"Label_EyeQ_{split}.csv")
        counts = collections.Counter(QUALITY_NAMES[r["quality"]] for r in rows)
        print(f"eyeq_{split}={len(rows)} quality={dict(counts)}")
        for row in rows:
            key = stem(row["image"])
            duplicated += key in eyeq
            eyeq[key] = (split, row["quality"], row["DR_grade"])
    print(f"eyeq_unique={len(eyeq)} duplicated={duplicated}")

    for split, source, source_name in (("train", train, "trainLabels"), ("test", solution, "solution")):
        names = [name for name, value in eyeq.items() if value[0] == split]
        missing = [name for name in names if name not in source]
        mismatched = [name for name in names if name in source and source[name] != eyeq[name][2]]
        print(f"eyeq_{split}_vs_{source_name}: compared={len(names) - len(missing)} "
              f"missing={len(missing)} mismatched={len(mismatched)} examples={mismatched[:5]}")
        if missing or mismatched:
            failures.append(f"EyeQ {split} vs {source_name}: {len(missing)} missing, {len(mismatched)} mismatched")

    eyeq_ids = {EYE_NAME.match(n)[1] for n in eyeq if EYE_NAME.match(n)}
    in_eyeq_patients = sum(EYE_NAME.match(n)[1] in eyeq_ids for n in all_grades if EYE_NAME.match(n))
    print(f"eyeq_patients={len(eyeq_ids)} images_of_eyeq_patients={in_eyeq_patients} "
          f"images_of_other_patients={len(all_grades) - in_eyeq_patients}")

    for split in ("train", "test", None):
        rows = [v for v in eyeq.values() if split is None or v[0] == split]
        for quality, label in QUALITY_NAMES.items():
            subset = [(v[1], v[2]) for v in rows if v[1] == quality]
            print(f"referable eyeq={split or 'all'} {label}: {referable_rate(subset)}")

    grades_path = labels_dir / "messidor_data.csv"
    if grades_path.exists():
        rows = read_rows(grades_path)
        print(f"messidor_grades_rows={len(rows)} columns={list(rows[0])}")
        print(f"messidor_adjudicated_dr={dict(sorted(collections.Counter(r['adjudicated_dr_grade'] for r in rows).items()))}")
        print(f"messidor_gradable={dict(collections.Counter(r['adjudicated_gradable'] for r in rows))}")
        if len(sys.argv) > 2 and sys.argv[2] != "-":
            with Path(sys.argv[2]).open(newline="", encoding="utf-8-sig") as handle:
                pair_rows = list(csv.reader(handle, delimiter=";"))
            paired = {cell.strip().lower() for row in pair_rows[1:] for cell in row if cell.strip()}
            graded = {r["image_id"].strip().lower() for r in rows}
            print(f"messidor_pairs_rows={len(pair_rows) - 1} paired_images={len(paired)} graded={len(graded)} "
                  f"paired_not_graded={len(paired - graded)} graded_not_paired={len(graded - paired)}")
            print(f"examples paired_not_graded={sorted(paired - graded)[:3]} graded_not_paired={sorted(graded - paired)[:3]}")

    print("FAILURES:" if failures else "ALL CRITERIA PASSED")
    for failure in failures:
        print(f"  {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
