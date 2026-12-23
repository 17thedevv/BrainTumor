"""Đổi chính sách trọng số SVM trên các encoder đã khóa để tách tác động."""

import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from shutil import copyfile

import joblib
import numpy as np

from scripts.feature_fusion_sweep import TrainingLog
from src.common import CLASSES, MANIFEST, ROOT, read_json, read_manifest, sha256, write_json
from src.feature_fusion import build_encoder, fit_svm, prepare_validation_inputs, torch
from src.train import load_checkpoint, seed_all


SWAPS = (("CNN", "fixed", "dynamic"), ("SVM", "dynamic", "fixed"))


def reference_predictions(report_path, result, features, rows):
    checkpoint = report_path.parent / result["checkpoint"]
    if sha256(checkpoint) != result["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint khác SHA-256 đã lưu: {checkpoint}")
    pipeline = joblib.load(checkpoint)
    archived = read_manifest(report_path.parent / result["predictions"])
    if [(item["path"], item["label"]) for item in archived] != [(row["path"], row["label"]) for row in rows]:
        raise ValueError("CSV đối chứng không khớp đường dẫn và nhãn Validation.")
    expected = np.array([CLASSES.index(item["prediction"]) for item in archived])
    if not np.array_equal(pipeline.predict(features), expected):
        raise ValueError(f"Encoder đã nạp không tái tạo dự đoán đối chứng: {checkpoint}")


def same_hyperparameters(config):
    trial, = config["cnn_trials"]
    return (
        {key: value for key, value in config.items() if key not in {"cnn_trials", "class_weight_counts"}},
        {key: value for key, value in trial.items() if key != "id"},
    )


def load_encoder(path, result, manifest_hash, size, device):
    source = path.parent / result["encoder"]
    if sha256(source) != result["encoder_sha256"]:
        raise ValueError(f"Encoder khác SHA-256 đã lưu: {source}")
    saved = load_checkpoint(source)
    if saved["manifest_sha256"] != manifest_hash or saved["image_size"] != size or tuple(saved["classes"]) != CLASSES:
        raise ValueError(f"Thông tin encoder không khớp thí nghiệm: {source}")
    encoder = build_encoder(size)
    encoder.load_state_dict(saved["encoder"])
    return source, encoder.to(device).eval()


def run_ablation(manifest, references, output, device):
    """Fit sáu lượt SVM và giữ đúng hai nguồn embedding đã huấn luyện trước đó."""
    manifest_hash, locked_hash = sha256(manifest), sha256(MANIFEST)
    if [row for row in read_manifest(manifest) if row["split"] != "train"] != [
        row for row in read_manifest(MANIFEST) if row["split"] != "train"
    ]:
        raise ValueError("Validation hoặc Test khác manifest đã khóa.")
    output.mkdir(parents=True, exist_ok=False)
    seed_all(42)
    torch.use_deterministic_algorithms(True)
    size = 72
    print("Chuẩn bị ảnh và đặc trưng 72 × 72 trên Train, Validation.", flush=True)
    train_images, train_labels, train_texture, valid_images, valid_labels, valid_texture, valid_rows = (
        prepare_validation_inputs(manifest, size)
    )
    train_tensor = torch.as_tensor(train_images, device=device, dtype=torch.float32).unsqueeze(1) / 255
    valid_tensor = torch.as_tensor(valid_images, device=device, dtype=torch.float32).unsqueeze(1) / 255
    del train_images, valid_images
    comparison = {"manifest_sha256": manifest_hash, "locked_manifest_sha256": locked_hash, "trials": []}
    for seed, paths in references.items():
        reports = {mode: read_json(path) for mode, path in paths.items()}
        dynamic, fixed = reports["dynamic"], reports["fixed"]
        for report in reports.values():
            if (report["manifest_sha256"] != manifest_hash or report["train_images"] != len(train_labels)
                    or report["validation_images"] != len(valid_labels)
                    or report["config"]["seed"] != seed or report["config"]["image_size"] != size
                    or report["device"] != device or report["gpu"] != torch.cuda.get_device_name(device)):
                raise ValueError(f"Đối chứng khác manifest, thiết bị hoặc cấu hình ở seed {seed}.")
        if (same_hyperparameters(dynamic["config"]) != same_hyperparameters(fixed["config"])
                or dynamic["config"].get("class_weight_counts") is not None
                or not fixed["config"].get("class_weight_counts")):
            raise ValueError(f"Chính sách trọng số không khớp hai đối chứng ở seed {seed}.")
        for name, cnn_mode, svm_mode in SWAPS:
            trial_id = f"FF-W4121-{name}-S{seed}"
            directory = output / trial_id
            directory.mkdir()
            row = {"id": trial_id, "seed": seed, "fixed_for": name, "log": f"{trial_id}/train.log"}
            with (output / row["log"]).open("x", encoding="utf-8", buffering=1) as file:
                stream = TrainingLog(file, sys.stdout)
                with redirect_stdout(stream), redirect_stderr(stream):
                    try:
                        source_path, cnn_report = paths[cnn_mode], reports[cnn_mode]
                        svm_path, svm_report = paths[svm_mode], reports[svm_mode]
                        new_config = svm_report["config"]
                        batch_size = new_config["batch_size"]
                        source, encoder = load_encoder(source_path, cnn_report["best_by_method"]["fusion"],
                                                       manifest_hash, size, device)
                        print(f"{trial_id} | CNN {cnn_mode} | SVM {svm_mode}", flush=True)
                        print(f"Nguồn encoder {source} | SHA-256 {sha256(source)}", flush=True)
                        print(f"Lưới C {new_config['svm_c']} | số mẫu tham chiếu SVM {new_config.get('class_weight_counts')}",
                              flush=True)
                        encoder_path = Path(copyfile(source, directory / "encoder.pt"))
                        with torch.inference_mode():
                            train_emb = np.concatenate([encoder(x).cpu().numpy() for x in train_tensor.split(batch_size)])
                            valid_emb = np.concatenate([encoder(x).cpu().numpy() for x in valid_tensor.split(batch_size)])
                        train_fused = np.column_stack((train_texture, train_emb))
                        valid_fused = np.column_stack((valid_texture, valid_emb))
                        for method, data in (("cnn", valid_emb), ("fusion", valid_fused)):
                            reference_predictions(source_path, cnn_report["best_by_method"][method], data, valid_rows)
                        print("Đã tái tạo đủ dự đoán Validation của CNN nguồn cho cả hai nhánh.", flush=True)

                        texture_result = svm_report["best_by_method"]["texture"]
                        reference_predictions(svm_path, texture_result, valid_texture, valid_rows)
                        print("HOG + GLCM dùng checkpoint đã fit với cùng chính sách SVM, đã đối chiếu dự đoán.", flush=True)
                        results = {
                            method: fit_svm(method, trial_id, train, validation, train_labels, valid_labels,
                                            new_config, directory, valid_rows, encoder_path=encoder_path)
                            for method, train, validation in (
                                ("cnn", train_emb, valid_emb), ("fusion", train_fused, valid_fused),
                            )
                        }
                        config = {
                            "seed": seed, "image_size": size, "cnn_policy": cnn_mode, "svm_policy": svm_mode,
                            "cnn_config": cnn_report["config"], "svm_config": new_config,
                        }
                        result_path = directory / "validation.json"
                        write_json(result_path, {
                            "config": config, "manifest_sha256": manifest_hash, "encoder_reference": str(source_path),
                            "texture_reference": str(svm_path), "best_by_method": results,
                        })
                        row.update(status="completed", result=result_path.relative_to(output).as_posix(),
                                   texture_macro_f1=texture_result["macro_f1"], cnn_macro_f1=results["cnn"]["macro_f1"],
                                   fusion_macro_f1=results["fusion"]["macro_f1"])
                        print(f"Xong {trial_id}", flush=True)
                    except Exception as error:
                        traceback.print_exc()
                        row.update(status="failed", error=f"{type(error).__name__}: {error}")
            comparison["trials"].append(row)
            write_json(output / "comparison.json", comparison)
    if sha256(manifest) != manifest_hash or sha256(MANIFEST) != locked_hash:
        raise ValueError("Manifest thay đổi trong khi chạy.")
    return comparison
