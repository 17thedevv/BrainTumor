"""Chạy đúng ba checkpoint đã khóa trên manifest Test ngoài nguồn."""

import argparse
from collections import Counter
import hashlib
from pathlib import PurePosixPath
import zlib

import joblib
import numpy as np
import torch

from scripts.download_external_mri import PLAN, RAW
from scripts.patient_benchmark import OUTPUT as DEVELOPMENT, cnn_outputs, compact_embeddings, persist_predictions, verified_lock, verify_images
from scripts.prepare_external_mri import LOCK, MANIFEST
from src.common import CLASSES, read_json, read_manifest, sha256, write_csv, write_json
from src.feature_fusion import build_encoder, load_split, texture_features
from src.train import load_checkpoint

OUTPUT = LOCK.parent / "test"


def class_f1(true, predicted):
    labels = np.arange(len(CLASSES))
    actual = true[..., None] == labels
    guesses = predicted[..., None] == labels
    support = actual.sum(axis=-2) + guesses.sum(axis=-2)
    return np.divide(2 * (actual & guesses).sum(axis=-2), support,
                     out=np.zeros_like(support, dtype=float), where=support > 0)


def paired_macro_f1(truth, first, second):
    rng = np.random.default_rng(42)
    indices = np.column_stack([rng.choice(group, (5000, len(group)), replace=True)
                               for label in range(len(CLASSES))
                               if len(group := np.flatnonzero(truth == label))])
    deltas = (class_f1(truth[indices], first[indices]) - class_f1(truth[indices], second[indices])).mean(axis=1)
    return {
        "bootstrap_95_ci_points": np.percentile(deltas * 100, [2.5, 97.5]).tolist(),
        "only_first_correct": int(((first == truth) & (second != truth)).sum()),
        "only_second_correct": int(((first != truth) & (second == truth)).sum()),
    }


def verify_paired_downloads(cases):
    indexes = {
        group: {item["path"]: item for item in read_json(RAW / f"{group}_index.json")}
        for group in ("meningioma", "pituitary-tumor")
    }
    for case in cases.values():
        if case["label"] not in ("meningioma", "pituitary"):
            continue
        group, subject, _ = PurePosixPath(case["reference"]).parts
        entry = indexes[group][case["reference"]]
        path = RAW / case["label"] / f"{subject}.nii.gz"
        if path.stat().st_size != entry["size"]:
            raise ValueError(f"Kích thước NIfTI khác mục ZIP: {path.name}")
        checksum = hashlib.sha256()
        crc = 0
        with path.open("rb") as stream:
            while data := stream.read(1024 * 1024):
                checksum.update(data)
                crc = zlib.crc32(data, crc)
        if f"{crc:08x}" != entry["crc32"] or checksum.hexdigest() != case["source_sha256"]:
            raise ValueError(f"NIfTI không khớp chỉ mục ZIP và khóa Test: {path.name}")


def verify_external():
    plan = read_json(PLAN)
    frozen = read_json(LOCK)
    model_lock, study, development = verified_lock()
    if (frozen["plan_sha256"] != sha256(PLAN) or frozen["manifest_sha256"] != sha256(MANIFEST)
            or frozen["development_lock_sha256"] != sha256(model_lock) or frozen["models"] != plan["models"]
            or tuple(plan["labels"]) != CLASSES):
        raise ValueError("Kế hoạch, manifest ngoài nguồn hoặc khóa checkpoint đã thay đổi.")
    if tuple(plan["models"]) != ("EXP-02", "FF-RESNET", "FF-COMPACT"):
        raise ValueError("Ba checkpoint trong kế hoạch không đúng với đợt đánh giá.")
    rows = read_manifest(MANIFEST)
    by_patient = {}
    for row in rows:
        identity = (row["source"], row["label"])
        if row["split"] != "test" or not row["patient_id"] or by_patient.setdefault(row["patient_id"], identity) != identity:
            raise ValueError("Manifest ngoài nguồn có hàng thiếu hoặc mã ca xung đột.")
    if set(by_patient) & {row["patient_id"] for row in development}:
        raise ValueError("Mã bệnh nhân giao với benchmark phát triển.")
    if Counter(label for _, label in by_patient.values()) != {label: plan["patients_per_label"] for label in CLASSES}:
        raise ValueError("Số ca theo nhãn khác kế hoạch.")
    if set(Counter(row["patient_id"] for row in rows).values()) != {plan["slices_per_patient"]}:
        raise ValueError("Số lát theo ca khác kế hoạch.")
    for path, expected in frozen["source_index_sha256"].items():
        if sha256(RAW / path) != expected:
            raise ValueError(f"Chỉ mục nguồn khác khóa: {path}")
    verify_paired_downloads(frozen["cases"])
    verify_images(rows)
    return plan, study, rows


def evaluate(device, workers):
    plan, study, rows = verify_external()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    lock_sha = sha256(LOCK)
    print(f"Khóa Test {lock_sha} | {len(rows)} lát | {len({row['patient_id'] for row in rows})} ca", flush=True)
    selected = study["selected"]
    size = load_checkpoint(DEVELOPMENT / "validation/compact_encoder.pt")["size"]
    images, _ = load_split(rows, size)
    texture = texture_features(images)
    baseline = cnn_outputs("EXP-02", rows, device, workers)
    embedding_resnet = cnn_outputs("EXP-02", rows, device, workers, embedding=True)
    encoder = build_encoder(size).to(device).eval()
    encoder.load_state_dict(load_checkpoint(DEVELOPMENT / "validation/compact_encoder.pt")["encoder"])
    embedding_small = compact_embeddings(images, encoder, device)
    prediction = {"EXP-02": baseline}
    for name, features in (("FF-RESNET", embedding_resnet), ("FF-COMPACT", embedding_small)):
        pipeline = joblib.load(DEVELOPMENT / selected[name]["model"])
        prediction[name] = pipeline.predict(np.column_stack((texture, features)))

    test, cases_by_model = {}, {}
    for name in plan["models"]:
        test[name] = persist_predictions(OUTPUT, name, rows, prediction[name])
        cases_by_model[name] = read_manifest(OUTPUT / f"{name}-patients.csv")
        score = test[name]["patient"]
        print(f"{name} | Accuracy theo ca {score['accuracy']:.4%} | Macro F1 theo ca {score['macro_f1']:.4%}", flush=True)

    reference = cases_by_model["EXP-02"]
    pairs = [(row["patient_id"], row["truth"]) for row in reference]
    truth = np.array([CLASSES.index(row["truth"]) for row in reference])
    base_labels = np.array([CLASSES.index(row["prediction"]) for row in reference])
    paired = {}
    breakdown = []
    for name, other in cases_by_model.items():
        if pairs != [(row["patient_id"], row["truth"]) for row in other]:
            raise ValueError("Hai pipeline khác danh sách ca hoặc nhãn thật.")
        patient_labels = np.array([CLASSES.index(row["prediction"]) for row in other])
        matrix = np.array(test[name]["patient"]["confusion_matrix"])
        for i, label in enumerate(CLASSES):
            breakdown.append({"model": name, "label": label, "patients": int(matrix[i].sum()),
                              "correct": int(matrix[i, i]), "f1": float(class_f1(truth, patient_labels)[i])})
        if name != "EXP-02":
            paired[name] = paired_macro_f1(truth, patient_labels, base_labels)
    write_csv(OUTPUT / "patient_by_class.csv", breakdown[0].keys(), breakdown)
    write_json(OUTPUT / "summary.json", {
        "external_lock_sha256": lock_sha, "development_lock_sha256": read_json(LOCK)["development_lock_sha256"],
        "test": test, "paired_vs_resnet18": paired,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate(torch.device(args.device), args.workers)
