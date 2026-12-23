"""Đối chiếu kết quả Test đã lưu và đo suy luận CPU trên ảnh Validation."""

from collections import defaultdict
from datetime import datetime
from functools import partial
from hashlib import sha256 as hash_bytes
from time import perf_counter_ns
import platform

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from scripts.audit_patient_split import audit_patient_split
from scripts.feature_fusion_test import LOCK, OUTPUT
from scripts.feature_fusion_weight_ablation import load_encoder
from scripts.freeze import LOCK as BASELINE_LOCK, validate_lock
from src.common import CLASSES, DATA, MANIFEST, METRICS, ROOT, read_json, read_manifest, sample_rows, sha256, write_json
from src.data import frame, to_tensor
from src.feature_fusion import texture_features
from src.fusion_inference import prepare_image
from src.inference import decode_image, restore_model

SAMPLE_SEED = 124
IMAGES_PER_CLASS = 16
WARMUP = 12
REPEATS = 3
THREADS = 4


def load_predictions(path, rows, label_key="label"):
    predictions = read_manifest(path)
    received = [(row["path"], row[label_key]) for row in predictions]
    expected = [(row["path"], row["label"]) for row in rows]
    if received != expected or not all(row["prediction"] in CLASSES for row in predictions):
        raise ValueError(f"Dự đoán không khớp manifest: {path}")
    return [row["prediction"] for row in predictions]


def classification(truth, predictions, reference):
    accuracy = accuracy_score(truth, predictions)
    macro_f1 = f1_score(truth, predictions, labels=CLASSES, average="macro")
    if not np.allclose((accuracy, macro_f1), (reference["accuracy"], reference["macro_f1"]), rtol=0, atol=1e-12):
        raise ValueError("Chỉ số tính từ dự đoán khác báo cáo đã lưu.")
    return {
        "accuracy": accuracy, "macro_f1": macro_f1,
        "f1_by_class": dict(zip(CLASSES, f1_score(truth, predictions, labels=CLASSES, average=None), strict=True)),
        "confusion_matrix": confusion_matrix(truth, predictions, labels=CLASSES).tolist(),
    }


def paired_counts(truth, first, second):
    first_correct = np.asarray(first) == truth
    second_correct = np.asarray(second) == truth
    return {
        "first_only_correct": int((first_correct & ~second_correct).sum()),
        "second_only_correct": int((~first_correct & second_correct).sum()),
        "both_correct": int((first_correct & second_correct).sum()),
        "both_wrong": int((~first_correct & ~second_correct).sum()),
    }


def baseline_predict(payload, model, size):
    tensor = to_tensor(frame(decode_image(payload), size)).unsqueeze(0)
    return CLASSES[int(model(tensor).argmax(dim=1).item())]


def branch_predict(payload, size, svm, method, encoder):
    gray = prepare_image(decode_image(payload), size)
    blocks = []
    if method in ("texture", "fusion"):
        blocks.append(texture_features(gray[None]))
    if method in ("cnn", "fusion"):
        tensor = torch.as_tensor(gray, dtype=torch.float32)[None, None] / 255
        blocks.append(encoder(tensor).numpy())
    return CLASSES[int(svm.predict(np.column_stack(blocks))[0])]


def benchmark(validation, predictors, branch_predictions):
    samples = sample_rows(validation, IMAGES_PER_CLASS, SAMPLE_SEED)
    if len(samples) != IMAGES_PER_CLASS * len(CLASSES):
        raise ValueError("Không đủ mẫu Validation ở từng lớp.")
    payloads = []
    for row in samples:
        payload = (DATA / row["path"]).read_bytes()
        if hash_bytes(payload).hexdigest() != row["sha256"]:
            raise ValueError(f"Ảnh Validation khác manifest: {row['path']}")
        payloads.append(payload)

    torch.set_num_threads(THREADS)
    timings = defaultdict(list)
    with threadpool_limits(limits=THREADS), torch.inference_mode():
        for name, predictor in predictors.items():
            for row, payload in zip(samples, payloads, strict=True):
                guess = predictor(payload)
                if name in branch_predictions and guess != branch_predictions[name][row["path"]]:
                    raise ValueError(f"{name} không tái tạo nhãn Validation: {row['path']}")
            for payload in payloads[:WARMUP]:
                predictor(payload)

        names = tuple(predictors)
        for repeat in range(REPEATS):
            for index, payload in enumerate(payloads):
                offset = (repeat + index) % len(names)
                for name in names[offset:] + names[:offset]:
                    started = perf_counter_ns()
                    predictors[name](payload)
                    timings[name].append((perf_counter_ns() - started) / 1e6)

    return {
        "processor": platform.processor(), "platform": platform.platform(), "torch": torch.__version__,
        "threads": THREADS, "seed": SAMPLE_SEED, "sample_paths": [row["path"] for row in samples],
        "warmup": WARMUP, "repeats": REPEATS, "branch_prediction_checks": len(samples),
        "timings_ms": {name: {"p50": float(np.median(times)), "p95": float(np.percentile(times, 95)),
                              "per_image": times} for name, times in timings.items()},
    }


def main():
    baseline = validate_lock()
    fusion_lock = read_json(LOCK)
    # Lượt đối chiếu dùng artifact đã khóa. Mã và notebook của lượt Test lịch sử có thể có kiểu xuống dòng khác.
    for name, expected in fusion_lock["sha256"].items():
        if name.startswith(("data/", "experiments/")) and sha256(ROOT / name) != expected:
            raise ValueError(f"Artifact khác bản đã khóa: {name}")
    fusion_manifest = ROOT / fusion_lock["training_manifest"]
    validation = read_manifest(MANIFEST, "validation")
    test = read_manifest(MANIFEST, "test")
    if (validation != read_manifest(fusion_manifest, "validation")
            or test != read_manifest(fusion_manifest, "test")):
        raise ValueError("Validation hoặc Test khác nhau giữa các thí nghiệm.")
    print(f"Manifest khớp từng hàng trên {len(validation)} Validation và {len(test)} Test.", flush=True)

    report_path = ROOT / fusion_lock["validation_report"]
    report = read_json(report_path)
    fusion_validation = report["best_by_method"]
    size = report["config"]["image_size"]
    encoder_path, encoder = load_encoder(report_path, fusion_validation["fusion"], report["manifest_sha256"], size, "cpu")
    test_paths = {"fusion": OUTPUT / "test_predictions.csv"}
    fusion_test = read_json(OUTPUT / "test_metrics.json")
    if fusion_test["selection_sha256"] != sha256(LOCK):
        raise ValueError("Báo cáo Test Fusion không trỏ tới khóa hiện tại.")
    test_predictions = {"fusion": load_predictions(test_paths["fusion"], test)}
    references = {"fusion": fusion_test}
    checkpoints, predictors, validation_metrics, branch_predictions = {}, {}, {}, {}
    valid_paths = {}
    truth_validation = [row["label"] for row in validation]
    truth_test = [row["label"] for row in test]

    for candidate in baseline["candidates"]:
        name = candidate["id"]
        checkpoint = ROOT / candidate["checkpoint"]
        model, config, _ = restore_model(checkpoint)
        checkpoints[name] = (checkpoint,)
        predictors[name] = partial(baseline_predict, model=model, size=config["size"])
        validation_metrics[name] = candidate["validation"]
        test_paths[name] = METRICS / f"{name}_predictions.csv"
        test_predictions[name] = load_predictions(test_paths[name], test, "truth")
        references[name] = read_json(METRICS / f"{name}_test.json")

    for method, result in fusion_validation.items():
        path = report_path.parent / result["checkpoint"]
        if sha256(path) != result["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint nhánh khác bản Validation: {path}")
        checkpoints[method] = (encoder_path, path) if result["encoder"] else (path,)
        predictors[method] = partial(branch_predict, size=size, svm=joblib.load(path), method=method, encoder=encoder)
        valid_paths[method] = report_path.parent / result["predictions"]
        predictions = load_predictions(valid_paths[method], validation)
        validation_metrics[method] = classification(truth_validation, predictions, result)
        branch_predictions[method] = dict(zip((row["path"] for row in validation), predictions, strict=True))

    test_metrics = {name: classification(truth_test, guesses, references[name])
                    for name, guesses in test_predictions.items()}
    counts = np.asarray(validation_metrics["fusion"]["confusion_matrix"])
    test_counts = np.asarray(test_metrics["fusion"]["confusion_matrix"]).sum(axis=1)
    weighted = counts / counts.sum(axis=1, keepdims=True) * test_counts[:, None]
    weighted_f1 = np.mean(2 * weighted.diagonal() / (weighted.sum(axis=0) + test_counts))
    print("Đã đối chiếu dự đoán Test lưu sẵn. Bắt đầu đo CPU trên Validation.", flush=True)
    timing = benchmark(validation, predictors, branch_predictions)
    output = METRICS / "mri_benchmark_review.json"
    write_json(output, {
        "timestamp": datetime.now().astimezone().isoformat(),
        "sha256": {path.relative_to(ROOT).as_posix(): sha256(path) for path in (
            BASELINE_LOCK, LOCK, MANIFEST, fusion_manifest, OUTPUT / "test_metrics.json",
            *valid_paths.values(), *test_paths.values(),
        )},
        "patient_split_audit": {path.name: audit_patient_split(read_manifest(path))
                                for path in (MANIFEST, fusion_manifest)},
        "validation": validation_metrics, "test_from_saved_predictions": test_metrics,
        "fusion_class_mix_adjusted_macro_f1": float(weighted_f1),
        "test_fusion_vs_resnet18": paired_counts(truth_test, test_predictions["fusion"], test_predictions["EXP-02"]),
        "validation_fusion_vs_texture": paired_counts(truth_validation, list(branch_predictions["fusion"].values()),
                                                       list(branch_predictions["texture"].values())),
        "checkpoint_bytes": {name: sum(path.stat().st_size for path in files) for name, files in checkpoints.items()},
        "cpu_benchmark": timing,
    })
    print(f"Đã lưu kết quả, mã băm và từng lần đo tại {output.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
