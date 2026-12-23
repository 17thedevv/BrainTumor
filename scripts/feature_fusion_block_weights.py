"""So sánh tỷ trọng hai khối đặc trưng Feature Fusion trên Validation."""

import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from importlib.metadata import version
from statistics import mean, pstdev

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline

from scripts.feature_fusion_sweep import TrainingLog
from scripts.feature_fusion_weight_ablation import load_encoder, reference_predictions
from src.common import CLASSES, MANIFEST, ROOT, read_json, read_manifest, sha256, write_csv, write_json
from src.feature_fusion import LABEL_IDS, prepare_validation_inputs, torch
from src.train import scores, seed_all


SEEDS = (42, 43, 44)
CNN_WEIGHTS = (0.5, 1.0, 2.0, 4.0, 8.0)
PREDICTION_FIELDS = ("path", "label", "prediction")
SCORE_FIELDS = ("macro_f1", "meningioma_f1", "meningioma_recall", "meningioma_precision")


def weighted_fusion_pipeline(reference, texture_width, feature_width, cnn_weight):
    blocks = ColumnTransformer(
        [("texture", "passthrough", slice(0, texture_width)),
         ("cnn", "passthrough", slice(texture_width, feature_width))],
        transformer_weights={"cnn": cnn_weight},
    )
    return make_pipeline(clone(reference[0]), blocks, clone(reference[-1]))


def measure(truth, prediction):
    matrix = confusion_matrix(truth, prediction, labels=LABEL_IDS)
    glioma = CLASSES.index("glioma")
    meningioma = CLASSES.index("meningioma")
    true_positive = matrix[meningioma, meningioma]
    actual = matrix[meningioma].sum()
    predicted = matrix[:, meningioma].sum()
    return {
        **scores(truth, prediction),
        "meningioma_f1": float(2 * true_positive / (actual + predicted)),
        "meningioma_recall": float(true_positive / actual),
        "meningioma_precision": float(true_positive / predicted) if predicted else 0.0,
        "meningioma_to_glioma": int(matrix[meningioma, glioma]),
        "glioma_to_meningioma": int(matrix[glioma, meningioma]),
    }


def run_block_weights(manifest, reference_root, output):
    """Giữ encoder và cấu hình SVM cũ, chỉ nhân hệ số sau StandardScaler."""
    manifest_hash, original_hash = sha256(manifest), sha256(MANIFEST)
    if any(read_manifest(manifest, split) != read_manifest(MANIFEST, split)
           for split in ("validation", "test")):
        raise ValueError("Validation hoặc Test đã khác manifest MRI v1.")
    output.mkdir(parents=True, exist_ok=False)
    device = "cuda"
    gpu = torch.cuda.get_device_name(device)
    seed_all(SEEDS[0])
    torch.use_deterministic_algorithms(True)
    print(f"{gpu} | Chuẩn bị Train và Validation ở 72 × 72.", flush=True)
    train_images, train_labels, train_texture, valid_images, valid_labels, valid_texture, valid_rows = (
        prepare_validation_inputs(manifest, 72)
    )
    if len(train_labels) != 4121 or len(valid_rows) != 676:
        raise ValueError("Số lượng Train hoặc Validation không khớp kế hoạch.")
    train_tensor = torch.as_tensor(train_images, device=device, dtype=torch.float32).unsqueeze(1) / 255
    valid_tensor = torch.as_tensor(valid_images, device=device, dtype=torch.float32).unsqueeze(1) / 255
    del train_images, valid_images
    texture_width = train_texture.shape[1]
    plan = {
        "manifest_sha256": manifest_hash, "mri_v1_manifest_sha256": original_hash,
        "source_sha256": sha256(__file__), "train_images": len(train_labels),
        "validation_images": len(valid_rows), "size": 72, "seeds": SEEDS, "cnn_weights": CNN_WEIGHTS,
        "texture_weight": 1.0, "svm_c": 0.1, "gpu": gpu,
        "primary_metric": "Macro F1 Validation trung bình qua ba seed",
        "references": {},
    }
    write_json(output / "plan.json", plan)
    baselines = []
    trials = []

    for seed in SEEDS:
        report_path = reference_root / f"FF-IMG72-4121-S{seed}" / "run" / "validation.json"
        report = read_json(report_path)
        config = report["config"]
        old_fusion = report["best_by_method"]["fusion"]
        old_texture = report["best_by_method"]["texture"]
        if (
            report["manifest_sha256"] != manifest_hash or config["seed"] != seed
            or config["image_size"] != 72 or report["gpu"] != gpu
            or report["train_images"] != len(train_labels) or report["validation_images"] != len(valid_rows)
            or any(version(name) != value for name, value in report["libraries"].items())
            or old_fusion["c"] != 0.1 or old_texture["c"] != 0.1
        ):
            raise ValueError(f"Cấu hình hoặc môi trường khác đối chứng seed {seed}.")
        encoder_path, encoder = load_encoder(report_path, old_fusion, manifest_hash, 72, device)
        with torch.inference_mode():
            train_embedding = np.concatenate([
                encoder(batch).cpu().numpy() for batch in train_tensor.split(config["batch_size"])
            ])
            valid_embedding = np.concatenate([
                encoder(batch).cpu().numpy() for batch in valid_tensor.split(config["batch_size"])
            ])
        train_features = np.column_stack((train_texture, train_embedding))
        valid_features = np.column_stack((valid_texture, valid_embedding))
        references = {}
        for name, result, features in (
            ("fusion_old", old_fusion, valid_features), ("hog_glcm", old_texture, valid_texture)
        ):
            reference_predictions(report_path, result, features, valid_rows)
            csv_path = report_path.parent / result["predictions"]
            references[name] = np.array([CLASSES.index(row["prediction"]) for row in read_manifest(csv_path)])
            baselines.append({
                "seed": seed, "method": name, "predictions": csv_path.relative_to(ROOT).as_posix(),
                **measure(valid_labels, references[name]),
            })
        old_model = joblib.load(report_path.parent / old_fusion["checkpoint"])
        plan["references"][seed] = {
            "report": report_path.relative_to(ROOT).as_posix(), "report_sha256": sha256(report_path),
            "encoder": encoder_path.relative_to(ROOT).as_posix(), "encoder_sha256": old_fusion["encoder_sha256"],
            "fusion_sha256": old_fusion["checkpoint_sha256"], "hog_glcm_sha256": old_texture["checkpoint_sha256"],
        }
        write_json(output / "plan.json", plan)

        for weight in CNN_WEIGHTS:
            trial_id = f"FF-BLOCK-W{weight:g}-S{seed}".replace(".", "P")
            directory = output / trial_id
            directory.mkdir()
            log_path = directory / "train.log"
            with log_path.open("x", encoding="utf-8", buffering=1) as file:
                stream = TrainingLog(file, sys.stdout)
                with redirect_stdout(stream), redirect_stderr(stream):
                    try:
                        started = time.perf_counter()
                        print(f"{datetime.now().astimezone().isoformat()} | {trial_id} | CNN {weight:g} | HOG + GLCM 1 | C=0,1",
                              flush=True)
                        print(f"Manifest {manifest_hash} | encoder {old_fusion['encoder_sha256']}")
                        print(f"Đã tái tạo {len(valid_rows)}/{len(valid_rows)} dự đoán cho mỗi đối chứng.", flush=True)
                        pipeline = weighted_fusion_pipeline(old_model, texture_width, train_features.shape[1], weight)
                        pipeline.fit(train_features, train_labels)
                        prediction = pipeline.predict(valid_features)
                        if weight == 1 and not np.array_equal(prediction, references["fusion_old"]):
                            raise ValueError("Lượt tỷ trọng 1 không tái tạo dự đoán Fusion cũ.")
                        checkpoint = directory / "fusion.joblib"
                        joblib.dump(pipeline, checkpoint)
                        if not np.array_equal(joblib.load(checkpoint).predict(valid_features), prediction):
                            raise ValueError("Checkpoint vừa lưu không tái tạo dự đoán.")
                        predictions = directory / "validation_predictions.csv"
                        write_csv(predictions, PREDICTION_FIELDS, (
                            {"path": row["path"], "label": row["label"], "prediction": CLASSES[int(guess)]}
                            for row, guess in zip(valid_rows, prediction, strict=True)
                        ))
                        result = {
                            "id": trial_id, "seed": seed, "cnn_weight": weight, **measure(valid_labels, prediction),
                            "log": log_path.relative_to(output).as_posix(),
                            "predictions": predictions.relative_to(output).as_posix(),
                            "checkpoint": checkpoint.relative_to(output).as_posix(), "checkpoint_sha256": sha256(checkpoint),
                            "seconds": time.perf_counter() - started,
                        }
                        write_json(directory / "validation.json", {
                            **result, "confusion_matrix": confusion_matrix(valid_labels, prediction, labels=LABEL_IDS).tolist(),
                            "encoder_sha256": old_fusion["encoder_sha256"], "manifest_sha256": manifest_hash,
                        })
                        trials.append(result)
                        write_csv(output / "runs.csv", result.keys(), trials)
                        print(f"Hoàn tất {result['seconds']:.1f}s | Macro F1 {result['macro_f1']:.4%} | "
                              f"F1 meningioma {result['meningioma_f1']:.4%} | "
                              f"recall meningioma {result['meningioma_recall']:.4%}", flush=True)
                    except Exception:
                        traceback.print_exc()
                        raise

    if sha256(manifest) != manifest_hash or sha256(MANIFEST) != original_hash:
        raise ValueError("Manifest đã thay đổi trong lúc chạy.")
    groups = {str(weight): [row for row in trials if row["cnn_weight"] == weight] for weight in CNN_WEIGHTS}
    groups.update({name: [row for row in baselines if row["method"] == name] for name in ("fusion_old", "hog_glcm")})
    summary = [
        {"method": name, **{field: mean(row[field] for row in group) for field in SCORE_FIELDS},
         "macro_f1_sd": pstdev(row["macro_f1"] for row in group)}
        for name, group in groups.items()
    ]
    write_csv(output / "baselines.csv", baselines[0].keys(), baselines)
    write_csv(output / "summary.csv", summary[0].keys(), summary)
    return summary
