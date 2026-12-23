"""Đánh giá một lần checkpoint Feature Fusion đã khóa."""

import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from importlib.metadata import version

import joblib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from scripts.feature_fusion_sweep import TrainingLog
from src.common import CLASSES, DATA, MANIFEST, ROOT, read_json, read_manifest, sha256, write_csv, write_json
from src.feature_fusion import LABEL_IDS, load_split, texture_features, torch
from scripts.feature_fusion_weight_ablation import load_encoder
from src.train import scores, seed_all


LOCK = ROOT / "configs" / "feature_fusion_test_lock.json"
OUTPUT = ROOT / "experiments" / "FEATURE-FUSION-72-TEST"


def predict(rows, encoder, svm, config, device):
    images, truth = load_split(rows, config["image_size"])
    texture = texture_features(images)
    tensor = torch.as_tensor(images, device=device, dtype=torch.float32).unsqueeze(1) / 255
    with torch.inference_mode():
        embedding = np.concatenate([
            encoder(batch).cpu().numpy() for batch in tensor.split(config["batch_size"])
        ])
    features = np.column_stack((texture, embedding))
    return truth, svm.predict(features)


def verify_artifacts(lock):
    for path, expected in lock["sha256"].items():
        if sha256(ROOT / path) != expected:
            raise ValueError(f"Tệp đã thay đổi sau khi khóa: {path}")


def run_test():
    if OUTPUT.exists():
        raise FileExistsError(f"Lượt Test đã được ghi tại {OUTPUT}. Dùng lại kết quả đã lưu.")
    lock_hash = sha256(LOCK)
    lock = read_json(LOCK)
    verify_artifacts(lock)
    manifest = ROOT / lock["training_manifest"]
    report_path = ROOT / lock["validation_report"]
    report = read_json(report_path)
    config = report["config"]
    result = report["best_by_method"]["fusion"]
    if (
        result["trial"] != lock["selected"]
        or result["macro_f1"] != lock["validation_macro_f1"]
        or result["c"] != lock["svm_c"]
        or config["image_size"] != 72
        or report["manifest_sha256"] != sha256(manifest)
    ):
        raise ValueError("Thông tin Validation khác khóa lựa chọn.")
    valid_rows = read_manifest(MANIFEST, "validation")
    test_rows = read_manifest(MANIFEST, "test")
    if (
        len(valid_rows) != 676 or len(test_rows) != 1185
        or read_manifest(manifest, "validation") != valid_rows
        or read_manifest(manifest, "test") != test_rows
        or len({row["path"] for row in test_rows}) != len(test_rows)
        or {row["group_id"] for row in test_rows}.intersection(
            row["group_id"] for row in read_manifest(manifest, "train") + valid_rows
        )
    ):
        raise ValueError("Các tập đánh giá khác manifest khóa hoặc có trùng nhóm.")
    if any(version(name) != value for name, value in report["libraries"].items()):
        raise RuntimeError("Phiên bản thư viện phải khớp lượt Validation.")

    device = torch.device(report["device"])
    if torch.cuda.get_device_name(device) != report["gpu"]:
        raise RuntimeError("GPU phải khớp lượt Validation.")
    seed_all(config["seed"])
    torch.use_deterministic_algorithms(True)
    _, encoder = load_encoder(report_path, result, report["manifest_sha256"], config["image_size"], device)
    svm = joblib.load(report_path.parent / result["checkpoint"])
    valid_truth, valid_prediction = predict(valid_rows, encoder, svm, config, device)
    archive = read_manifest(report_path.parent / result["predictions"])
    recreated = [
        {"path": row["path"], "label": row["label"], "prediction": CLASSES[int(guess)]}
        for row, guess in zip(valid_rows, valid_prediction, strict=True)
    ]
    if recreated != archive or scores(valid_truth, valid_prediction)["macro_f1"] != result["macro_f1"]:
        raise ValueError("Checkpoint không tái tạo đầy đủ kết quả Validation.")
    verify_artifacts(lock)
    if sha256(LOCK) != lock_hash:
        raise ValueError("Khóa lựa chọn đã thay đổi.")

    # Giữ thư mục kể cả khi lỗi để chặn lượt Test thứ hai.
    OUTPUT.mkdir()
    started = datetime.now().astimezone().isoformat()
    with (OUTPUT / "test.log").open("x", encoding="utf-8", buffering=1) as log:
        stream = TrainingLog(log, sys.stdout)
        with redirect_stdout(stream), redirect_stderr(stream):
            try:
                print(f"{started} | Bắt đầu lượt Test duy nhất | {lock['selected']}", flush=True)
                print(f"SHA-256 khóa {lock_hash}")
                print(f"SHA-256 encoder {result['encoder_sha256']} | SHA-256 SVM {result['checkpoint_sha256']}")
                print(f"{report['gpu']} | {config['image_size']} × {config['image_size']} | C={result['c']:g}")
                print(f"Tái tạo đúng {len(archive)}/{len(valid_rows)} dự đoán Validation.", flush=True)
                for row in test_rows:
                    if sha256(DATA / row["path"]) != row["sha256"]:
                        raise ValueError(f"Ảnh Test khác manifest: {row['path']}")
                print(f"Đã đối chiếu SHA-256 của {len(test_rows)} ảnh Test.", flush=True)
                truth, prediction = predict(test_rows, encoder, svm, config, device)
                write_csv(OUTPUT / "test_predictions.csv", ("path", "label", "prediction"), (
                    {"path": row["path"], "label": row["label"], "prediction": CLASSES[int(guess)]}
                    for row, guess in zip(test_rows, prediction, strict=True)
                ))
                matrix = confusion_matrix(truth, prediction, labels=LABEL_IDS)
                write_csv(OUTPUT / "confusion_matrix.csv", ("label", *CLASSES), (
                    {"label": label, **dict(zip(CLASSES, row, strict=True))}
                    for label, row in zip(CLASSES, matrix, strict=True)
                ))
                figure = Figure(figsize=(7, 6), layout="constrained")
                FigureCanvasAgg(figure)
                axis = figure.subplots()
                ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(ax=axis, cmap="Blues")
                axis.set(title="Feature Fusion 72 × 72 · Test", xlabel="Dự đoán", ylabel="Nhãn gốc")
                figure.savefig(OUTPUT / "confusion_matrix.png", dpi=150)

                metrics = {
                    "checkpoint": lock["selected"], "selection_sha256": lock_hash,
                    "device": str(device), "gpu": report["gpu"], "libraries": report["libraries"],
                    "test_images": len(test_rows), **scores(truth, prediction),
                    "per_class": classification_report(
                        truth, prediction, labels=LABEL_IDS, target_names=CLASSES, output_dict=True,
                        zero_division=0,
                    ),
                    "labels": CLASSES, "confusion_matrix": matrix.tolist(),
                    "started_at": started, "completed_at": datetime.now().astimezone().isoformat(),
                }
                write_json(OUTPUT / "test_metrics.json", metrics)
                print(f"Hoàn tất | {len(test_rows)} ảnh | Accuracy {metrics['accuracy']:.4%} | "
                      f"Macro F1 {metrics['macro_f1']:.4%}", flush=True)
            except Exception:
                traceback.print_exc()
                raise
    return metrics
