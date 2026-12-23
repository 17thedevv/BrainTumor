"""Kiểm tra mức bao phủ mã bệnh nhân và giao nhau giữa các tập."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.common import MANIFEST, read_manifest, sha256

SPLITS = ("train", "validation", "test")


def audit_patient_split(rows):
    totals = Counter(row["split"] for row in rows)
    if set(totals) != set(SPLITS):
        raise ValueError("Manifest phải có đủ Train, Validation và Test.")
    missing = Counter()
    assignments = defaultdict(set)
    for row in rows:
        patient_id = (row.get("patient_id") or "").strip()
        if patient_id:
            assignments[patient_id].add(row["split"])
        else:
            missing[row["split"]] += 1

    overlaps = sum(len(splits) > 1 for splits in assignments.values())
    return {
        "images": {split: totals[split] for split in SPLITS},
        "images_missing_patient_id": {split: missing[split] for split in SPLITS},
        "known_patient_count": len(assignments),
        "known_patients_in_multiple_splits": overlaps,
        "complete_and_disjoint_by_supplied_id": not missing and overlaps == 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    report = audit_patient_split(read_manifest(args.manifest))
    print(json.dumps({"sha256": sha256(args.manifest), **report}, ensure_ascii=False, indent=2))
    if not report["complete_and_disjoint_by_supplied_id"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
