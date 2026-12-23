"""So sánh Feature Fusion CNN ×4 ở hai cỡ ảnh trên cùng Validation."""

import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from importlib.metadata import version
from statistics import mean, pstdev

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix

from scripts.feature_fusion_block_weights import PREDICTION_FIELDS, SCORE_FIELDS, SEEDS, measure, weighted_fusion_pipeline
from scripts.feature_fusion_sweep import TrainingLog
from src.common import CLASSES, MANIFEST, ROOT, read_json, read_manifest, sha256, write_csv, write_json
from src.feature_fusion import LABEL_IDS, build_encoder, prepare_validation_inputs, torch, train_encoder
from src.train import load_checkpoint, save_checkpoint, seed_all


def paired_meningioma(truth, previous, current):
    meningioma, glioma = CLASSES.index("meningioma"), CLASSES.index("glioma")
    is_meningioma = truth == meningioma
    previous_glioma = is_meningioma & (previous == glioma)
    current_glioma = is_meningioma & (current == glioma)
    return {
        "meningioma_glioma_persisted": int(np.count_nonzero(previous_glioma & current_glioma)),
        "meningioma_glioma_corrected": int(np.count_nonzero(previous_glioma & (current == meningioma))),
        "meningioma_glioma_to_other_error": int(np.count_nonzero(
            previous_glioma & (current != meningioma) & (current != glioma)
        )),
        "meningioma_new_glioma_errors": int(np.count_nonzero(~previous_glioma & current_glioma)),
        "meningioma_corrected": int(np.count_nonzero(is_meningioma & (previous != meningioma) & (current == meningioma))),
        "meningioma_new_errors": int(np.count_nonzero(is_meningioma & (previous == meningioma) & (current != meningioma))),
    }


def run_resolution(manifest, reference, output):
    plan_72 = read_json(reference / "plan.json")
    manifest_hash, original_hash = sha256(manifest), sha256(MANIFEST)
    if (
        plan_72["manifest_sha256"] != manifest_hash or plan_72["mri_v1_manifest_sha256"] != original_hash
        or plan_72["size"] != 72 or plan_72["texture_weight"] != 1 or plan_72["svm_c"] != 0.1
        or any(read_manifest(manifest, split) != read_manifest(MANIFEST, split) for split in ("validation", "test"))
    ):
        raise ValueError("Đối chứng khác cấu hình hoặc manifest.")
    device = "cuda"
    gpu = torch.cuda.get_device_name(device)
    if gpu != plan_72["gpu"]:
        raise ValueError("GPU khác lượt 72 × 72.")
    output.mkdir(parents=True, exist_ok=False)
    seed_all(SEEDS[0])
    torch.use_deterministic_algorithms(True)
    print(f"{gpu} | Chuẩn bị Train và Validation ở 96 × 96.", flush=True)
    train_images, train_labels, train_texture, valid_images, valid_labels, valid_texture, valid_rows = (
        prepare_validation_inputs(manifest, 96)
    )
    if len(train_labels) != 4121 or len(train_labels) != plan_72["train_images"] or len(valid_rows) != 676:
        raise ValueError("Số lượng ảnh khác đối chứng.")
    train_tensor = torch.as_tensor(train_images, device=device, dtype=torch.float32).unsqueeze(1) / 255
    valid_tensor = torch.as_tensor(valid_images, device=device, dtype=torch.float32).unsqueeze(1) / 255
    train_target = torch.as_tensor(train_labels, device=device)
    valid_target = torch.as_tensor(valid_labels, device=device)
    del train_images, valid_images
    truth_rows = [(row["path"], row["label"]) for row in valid_rows]
    trials = []
    comparisons = []
    for seed in SEEDS:
        trial_id = f"FF-IMG96-W4-S{seed}"
        directory = output / trial_id
        directory.mkdir()
        log_path = directory / "train.log"
        with log_path.open("x", encoding="utf-8", buffering=1) as log:
            stream = TrainingLog(log, sys.stdout)
            with redirect_stdout(stream), redirect_stderr(stream):
                try:
                    started = time.perf_counter()
                    print(f"{datetime.now().astimezone().isoformat()} | {trial_id} | 96 × 96 | CNN ×4", flush=True)
                    source = plan_72["references"][str(seed)]
                    report_path = ROOT / source["report"]
                    if sha256(report_path) != source["report_sha256"]:
                        raise ValueError("Báo cáo huấn luyện 72 × 72 khác SHA-256.")
                    report = read_json(report_path)
                    old_dir = reference / f"FF-BLOCK-W4-S{seed}"
                    old_run = read_json(old_dir / "validation.json")
                    old_pipeline_path = reference / old_run["checkpoint"]
                    old_predictions_path = reference / old_run["predictions"]
                    old_predictions = read_manifest(old_predictions_path)
                    if (
                        report["manifest_sha256"] != manifest_hash or report["config"]["seed"] != seed
                        or report["config"]["image_size"] != 72 or old_run["seed"] != seed
                        or old_run["cnn_weight"] != 4 or old_run["manifest_sha256"] != manifest_hash
                        or old_run["encoder_sha256"] != source["encoder_sha256"]
                        or sha256(old_pipeline_path) != old_run["checkpoint_sha256"]
                        or [(row["path"], row["label"]) for row in old_predictions] != truth_rows
                        or any(version(name) != value for name, value in report["libraries"].items())
                    ):
                        raise ValueError("Lượt đối chứng khác manifest, cấu hình hoặc môi trường đã lưu.")
                    previous = np.array([CLASSES.index(row["prediction"]) for row in old_predictions])
                    previous_metrics = measure(valid_labels, previous)
                    if any(previous_metrics[key] != old_run[key] for key in previous_metrics):
                        raise ValueError("Dự đoán và chỉ số của đối chứng không khớp.")
                    reference_pipeline = joblib.load(old_pipeline_path)
                    if reference_pipeline[-1].C != 0.1 or reference_pipeline[1].transformer_weights != {"cnn": 4.0}:
                        raise ValueError("Checkpoint 72 × 72 không có cấu hình ×4 đã ghi.")
                    config = {**report["config"], "image_size": 96, "svm_c": [0.1]}
                    old_trial, = config["cnn_trials"]
                    trial = {**old_trial, "id": trial_id}
                    config["cnn_trials"] = [trial]
                    write_json(directory / "config.json", config)
                    print(f"Manifest {manifest_hash} | Train {len(train_labels)} | Validation {len(valid_rows)}", flush=True)
                    print(f"Cấu hình CNN {config} | SVM C=0,1, khối HOG + GLCM ×1.", flush=True)
                    network, history = train_encoder(train_tensor, train_target, valid_tensor, valid_target, config, trial)
                    write_json(directory / "history.json", history)
                    encoder_path = directory / "encoder.pt"
                    save_checkpoint(encoder_path, {
                        "trial": trial, "manifest_sha256": manifest_hash, "classes": CLASSES,
                        "image_size": 96, "encoder": network[0].state_dict(),
                    })
                    encoder = build_encoder(96)
                    encoder.load_state_dict(load_checkpoint(encoder_path)["encoder"])
                    encoder = encoder.to(device).eval()
                    batch_size = config["batch_size"]
                    with torch.inference_mode():
                        train_embedding = np.concatenate([
                            encoder(batch).cpu().numpy() for batch in train_tensor.split(batch_size)
                        ])
                        valid_embedding = np.concatenate([
                            encoder(batch).cpu().numpy() for batch in valid_tensor.split(batch_size)
                        ])
                    train_features = np.column_stack((train_texture, train_embedding))
                    valid_features = np.column_stack((valid_texture, valid_embedding))
                    pipeline = weighted_fusion_pipeline(reference_pipeline, train_texture.shape[1], train_features.shape[1], 4.0)
                    pipeline.fit(train_features, train_labels)
                    current = pipeline.predict(valid_features)
                    svm_path = directory / "fusion.joblib"
                    joblib.dump(pipeline, svm_path)
                    if not np.array_equal(joblib.load(svm_path).predict(valid_features), current):
                        raise ValueError("Checkpoint vừa lưu không tái tạo dự đoán.")
                    predictions_path = directory / "validation_predictions.csv"
                    write_csv(predictions_path, (*PREDICTION_FIELDS, "prediction_72"), (
                        {"path": row["path"], "label": row["label"], "prediction": CLASSES[int(new)],
                         "prediction_72": CLASSES[int(old)]}
                        for row, old, new in zip(valid_rows, previous, current, strict=True)
                    ))
                    metrics = measure(valid_labels, current)
                    result = {
                        "id": trial_id, "seed": seed, **metrics, **paired_meningioma(valid_labels, previous, current),
                        "log": log_path.relative_to(output).as_posix(), "predictions": predictions_path.relative_to(output).as_posix(),
                        "encoder_sha256": sha256(encoder_path), "svm_sha256": sha256(svm_path),
                        "seconds": time.perf_counter() - started,
                    }
                    write_json(directory / "validation.json", {
                        **result, "manifest_sha256": manifest_hash, "config": config,
                        "reference_predictions_sha256": sha256(old_predictions_path),
                        "confusion_matrix": confusion_matrix(valid_labels, current, labels=LABEL_IDS).tolist(),
                    })
                    trials.append(result)
                    comparisons.extend([
                        {"seed": seed, "image_size": 72, **previous_metrics},
                        {"seed": seed, "image_size": 96, **metrics},
                    ])
                    write_csv(output / "runs.csv", result.keys(), trials)
                    write_csv(output / "comparison.csv", comparisons[0].keys(), comparisons)
                    print(f"Hoàn tất {result['seconds']:.1f}s | Macro F1 {metrics['macro_f1']:.4%} | "
                          f"F1 meningioma {metrics['meningioma_f1']:.4%} | recall {metrics['meningioma_recall']:.4%} | "
                          f"meningioma → glioma {previous_metrics['meningioma_to_glioma']} → {metrics['meningioma_to_glioma']}",
                          flush=True)
                except Exception:
                    traceback.print_exc()
                    raise

    if sha256(manifest) != manifest_hash or sha256(MANIFEST) != original_hash:
        raise ValueError("Manifest đã thay đổi trong lúc chạy.")
    summary = []
    for size in (72, 96):
        rows = [row for row in comparisons if row["image_size"] == size]
        summary.append({
            "image_size": size, **{key: mean(row[key] for row in rows) for key in SCORE_FIELDS},
            "macro_f1_sd": pstdev(row["macro_f1"] for row in rows),
            **{key: sum(row[key] for row in rows) for key in ("meningioma_to_glioma", "glioma_to_meningioma")},
        })
    write_csv(output / "summary.csv", summary[0].keys(), summary)
    write_json(output / "run_metadata.json", {
        "manifest_sha256": manifest_hash, "mri_v1_manifest_sha256": original_hash,
        "train_images": len(train_labels), "validation_images": len(valid_rows),
        "texture_width_96": train_texture.shape[1], "embedding_width": train_embedding.shape[1],
        "source_sha256": sha256(__file__), "reference_plan_sha256": sha256(reference / "plan.json"),
        "reference_root": reference.relative_to(ROOT).as_posix(), "gpu": gpu,
    })
    return summary
