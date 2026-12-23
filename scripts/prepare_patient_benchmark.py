"""Tạo manifest MRI chung, tách theo mã bệnh nhân từ Figshare và Gazi."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from scripts.audit_patient_split import audit_patient_split
from src.audit import SPLITS, duplicate_groups, fingerprint
from src.common import CLASSES, DATA, METRICS, ROOT, read_manifest, sha256, write_csv, write_json
from src.data import frame

FIGSHARE = ROOT / "data/raw/figshare-1512427"
GAZI = METRICS / "gazi_v2_t1_20261219_234922/slices.csv"
MANIFEST = ROOT / "data/manifests/patient_benchmark_v1.csv"
IMAGES = ROOT / "data/processed/patient_benchmark_v1/figshare"
FIGSHARE_LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}
ARCHIVES = {
    "1-766": "cdac0a7f4152cb34dd79b13543da96c37a6928ad8cb823e2662150b1a73ade54",
    "767-1532": "d18e896d14f7af791cdd3d9b9342f9f974742a06132effde5a5219209862b4ce",
    "1533-2298": "612d9f506c55c54db5f2f38b6d50741ef97a6d7c32b3e1be76e789674a97aefb",
    "2299-3064": "9a673c55d139133cfbc57097bf155b5ac9f33684ee97f40bf2afba332d416a3a",
}
SEED = 42


def convert_figshare(directory):
    import h5py

    records = []
    for span, checksum in ARCHIVES.items():
        archive = directory / f"brainTumorDataPublic_{span}.zip"
        if sha256(archive) != checksum:
            raise ValueError(f"ZIP không khớp bản Figshare đã xác minh: {archive}")
        with ZipFile(archive) as bundle:
            for member in sorted(bundle.namelist(), key=lambda name: int(Path(name).stem)):
                with h5py.File(BytesIO(bundle.read(member))) as source:
                    sample = source["cjdata"]
                    pid = "".join(chr(int(c)) for c in sample["PID"][()].ravel()).strip()
                    label = FIGSHARE_LABELS[int(sample["label"][()].item())]
                    pixels = sample["image"][()].T.astype(np.float32)
                intensity_range = float(np.ptp(pixels))
                if not pid or not np.isfinite(intensity_range) or intensity_range <= 0:
                    raise ValueError(f"Ảnh đồng màu hoặc thiếu mã ca: {member}")
                image = Image.fromarray(np.rint((pixels - pixels.min()) * (255 / intensity_range)).astype(np.uint8))
                path = IMAGES / label / f"{int(Path(member).stem):04d}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                image.save(path)
                records.append((pid, label, path))
    aliases = {pid: f"figshare-{index:03d}" for index, pid in enumerate(sorted({r[0] for r in records}), 1)}
    if len(aliases) != 233 or len(records) != 3064:
        raise ValueError("Số ca hoặc số ảnh Figshare khác công bố.")
    return [(aliases[pid], label, "Figshare", path) for pid, label, path in records]


def scan(record):
    patient, label, source, path = record
    with Image.open(path) as raw:
        image = raw.convert("L")
    return {
        "patient_id": patient, "path": Path(os.path.relpath(path, DATA)).as_posix(),
        "label": label, "origin": source, "sha256": sha256(path),
        "pixels": hashlib.sha256(f"{image.size}:".encode() + image.tobytes()).hexdigest(),
        "phash": fingerprint(image),
        "thumbnail": np.asarray(image.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float32) / 255,
        "model_pixels": {
            size: hashlib.sha256(frame(image, size).tobytes()).hexdigest() for size in (96, 160)
        },
    }


def split_patients(records):
    by_patient = defaultdict(list)
    for row in records:
        by_patient[row["patient_id"]].append(row)
    strata = {}
    for patient, rows in by_patient.items():
        stratum, = {(row["origin"], row["label"]) for row in rows}
        strata[patient] = stratum
    groups = sorted(by_patient)
    train, hold = train_test_split(
        groups, test_size=0.4, random_state=SEED, stratify=["/".join(strata[key]) for key in groups],
    )
    validation, test = train_test_split(
        hold, test_size=0.5, random_state=SEED, stratify=["/".join(strata[key]) for key in hold],
    )
    return by_patient, dict(zip(SPLITS, (train, validation, test), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figshare", type=Path, default=FIGSHARE)
    parser.add_argument("--gazi-index", type=Path, default=GAZI)
    args = parser.parse_args()
    if MANIFEST.exists():
        raise ValueError(f"Manifest đã tạo: {MANIFEST}. Dùng manifest hiện có cho mọi lượt.")
    records = convert_figshare(args.figshare)
    gazi = [(f"gazi-{row['subject']}", row["label"], "Gazi", (DATA / row["path"]).resolve())
            for row in read_manifest(args.gazi_index)]
    if len({item[0] for item in gazi}) != 100 or len(gazi) != 758:
        raise ValueError("Chỉ mục lát Gazi không khớp lượt đã xác minh.")
    print(f"Đã đọc {len(records)} lát Figshare và {len(gazi)} lát Gazi.", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        scanned = list(pool.map(scan, (*records, *gazi)))
    clusters, edges, _ = duplicate_groups(scanned)
    pixel_groups = defaultdict(set)
    for row in scanned:
        for size, digest in row["model_pixels"].items():
            pixel_groups[size, digest].add(row["patient_id"])
    collisions = [{row["patient_id"] for row in cluster} for cluster in clusters]
    collisions.extend(pixel_groups.values())
    excluded = set().union(*(group for group in collisions if len(group) > 1))
    candidates = [row for row in scanned if row["patient_id"] not in excluded]
    by_patient, splits = split_patients(candidates)
    rows = [
        {**{key: row[key] for key in ("path", "label", "patient_id", "sha256")},
         "label_id": CLASSES.index(row["label"]), "split": split, "source": row["origin"],
         "group_id": patient}
        for split, patients in splits.items() for patient in sorted(patients) for row in by_patient[patient]
    ]
    audit = audit_patient_split(rows)
    if not audit["complete_and_disjoint_by_supplied_id"] or len({row["path"] for row in rows}) != len(rows):
        raise ValueError("Tập mới có giao nhau theo ca hoặc đường dẫn lặp.")
    for split in SPLITS:
        if {row["label"] for row in rows if row["split"] == split} != set(CLASSES):
            raise ValueError(f"Tập {split} thiếu nhãn.")
    assigned = {row["path"]: row["split"] for row in rows}
    if any(assigned[edge["image_a"]] != assigned[edge["image_b"]] for edge in edges
           if edge["image_a"] in assigned and edge["image_b"] in assigned):
        raise ValueError("Phát hiện cặp ảnh qua bộ lọc nối hai tập.")
    counts = []
    for split in SPLITS:
        slice_counts = Counter((row["source"], row["label"]) for row in rows if row["split"] == split)
        patient_counts = Counter((by_patient[pid][0]["origin"], by_patient[pid][0]["label"]) for pid in splits[split])
        counts.extend({"split": split, "source": group[0], "class": group[1], "patients": count,
                       "images": slice_counts[group]} for group, count in sorted(patient_counts.items()))
    write_csv(MANIFEST, rows[0].keys(), rows)
    report = {
        "manifest_sha256": sha256(MANIFEST), "figshare_archives_sha256": ARCHIVES,
        "gazi_index_sha256": sha256(args.gazi_index), "seed": SEED,
        "excluded_patients": len(excluded), "excluded_images": len(scanned) - len(rows),
        "detected_near_or_exact_pairs": len(edges), "cross_split_detected_pairs": 0,
        "split_audit": audit, "counts": counts,
    }
    write_json(METRICS / "patient_benchmark_v1_audit.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
