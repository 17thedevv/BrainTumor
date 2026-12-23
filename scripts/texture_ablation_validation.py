"""Đo đóng góp riêng của HOG và GLCM trên Validation cấp bệnh nhân."""

from datetime import datetime, timezone
from math import sqrt

import joblib
import numpy as np
from PIL import Image
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
import torch

from scripts.download_external_mri import PLAN as EXTERNAL_V1_PLAN
from scripts.final_model_benchmark import OUTPUT as BENCHMARK, compare_cases, test_hashes
from scripts.patient_benchmark import OUTPUT as STUDY, persist_predictions, verified_lock, verify_images
from scripts.validate_mri_preprocessing import PLAN as VALIDATION_PLAN
from scripts.validate_mri_preprocessing import LockedModels, gazi_validation, views
from src.common import CLASSES, DATA, ROOT, read_json, read_manifest, sha256, write_json
from src.data import frame, to_tensor
from src.feature_fusion import texture_features
from src.fusion_inference import prepare_image

PLAN = ROOT / "configs/texture_ablation_validation_v1.json"
OUTPUT = ROOT / "experiments/TEXTURE-ABLATION-VAL-V1"
LEGACY_TEST = ROOT / "experiments/FEATURE-FUSION-72-TEST"


def frozen_tests():
    known = read_json(BENCHMARK / "summary.json")["tests_after"]
    checksums = test_hashes()
    if checksums != known:
        raise ValueError("Khóa hoặc kết quả Test khác bản đã đối chiếu khi chốt mô hình.")
    legacy = [ROOT / "configs/feature_fusion_test_lock.json",
              *(LEGACY_TEST / name for name in ("test_metrics.json", "test_predictions.csv", "confusion_matrix.csv"))]
    return checksums | {path.relative_to(ROOT).as_posix(): sha256(path) for path in legacy}


def load_images(rows):
    images = []
    for row in rows:
        with Image.open(DATA / row["path"]) as source:
            images.append(source.copy())
    return images


def validation_images(rows, plan):
    rule = read_json(VALIDATION_PLAN)
    frozen = read_json(BENCHMARK / "selection.json")
    if rule["split"] != "validation" or frozen["preprocessing"] != plan["preprocessing"]:
        raise ValueError("Cấu hình lát khác benchmark chốt mô hình.")
    config = next(variant for variant in rule["variants"] if variant["id"] == plan["preprocessing"])
    if config["vote"] != "all":
        raise ValueError("Cần giữ luật bỏ phiếu trên tất cả lát.")
    figshare = [row for row in rows if row["source"] == "Figshare"]
    originals = {row["path"]: image.convert("L")
                 for row, image in zip(figshare, load_images(figshare), strict=True)}
    gazi, _ = gazi_validation(rows, rule, read_json(EXTERNAL_V1_PLAN))
    view_rows, images = views(rows, originals, {}, gazi, config, rule)
    path = BENCHMARK / "validation_manifest.csv"
    expected = read_manifest(path)
    columns = ("path", "patient_id", "source", "label", "split")
    if (sha256(path) != frozen["validation_manifest_sha256"]
            or [{key: row[key] for key in columns} for row in view_rows] != expected):
        raise ValueError("Ảnh hoặc mã ca Validation khác manifest benchmark trước.")
    return view_rows, images


@torch.inference_mode()
def extract(images, models, glcm_dimensions):
    resnet = []
    for start in range(0, len(images), 32):
        batch = torch.stack([to_tensor(frame(image, models.size)) for image in images[start:start + 32]])
        resnet.append(models.encoder(batch.to(models.device)).cpu().numpy())
    gray = np.stack([prepare_image(image, models.compact_size) for image in images])
    compact = [models.compact(batch.to(models.device)).cpu().numpy()
               for batch in (torch.from_numpy(gray[:, None]).float() / 255).split(64)]
    texture = texture_features(gray)
    if not 0 < glcm_dimensions < texture.shape[1]:
        raise ValueError("Số chiều GLCM không hợp lệ trong vectơ HOG + GLCM.")
    return {"compact": np.concatenate(compact), "resnet18": np.concatenate(resnet),
            "hog": texture[:, :-glcm_dimensions], "glcm": texture[:, -glcm_dimensions:]}


def block_inputs(features, encoder, auxiliary):
    matrices = [features[name] for name in (encoder, *auxiliary)]
    return matrices[0] if not auxiliary else np.column_stack(matrices)


def pipeline(reference, sizes, fraction):
    if len(sizes) == 1:
        return clone(reference)
    offsets = np.cumsum([0, *sizes.values()])
    columns = [(name, "passthrough", slice(int(start), int(stop)))
               for name, start, stop in zip(sizes, offsets[:-1], offsets[1:], strict=True)]
    embedding_size = next(iter(sizes.values()))
    weights = {name: sqrt(fraction * embedding_size / size) for name, size in list(sizes.items())[1:]}
    return make_pipeline(clone(reference.named_steps["standardscaler"]),
                         ColumnTransformer(columns, transformer_weights=weights),
                         clone(reference.named_steps["linearsvc"]))


def main():
    plan = read_json(PLAN)
    if plan["evaluation_split"] != "validation":
        raise ValueError("Đối chứng này chỉ đánh giá Validation.")
    study_path, study, rows = verified_lock()
    train_rows = [row for row in rows if row["split"] == "train"]
    validation_rows = [row for row in rows if row["split"] == "validation"]
    if {row["patient_id"] for row in train_rows} & {row["patient_id"] for row in validation_rows}:
        raise ValueError("Mã bệnh nhân giao giữa Train và Validation.")
    verify_images((*train_rows, *validation_rows))
    before = frozen_tests()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    write_json(OUTPUT / "run.json", {"started_at_utc": datetime.now(timezone.utc).isoformat(),
                                    "plan_sha256": sha256(PLAN), "script_sha256": sha256(__file__),
                                    "checkpoint_lock_sha256": sha256(study_path),
                                    "validation_manifest_sha256": sha256(BENCHMARK / "validation_manifest.csv"),
                                    "tests_before": before})
    view_rows, val_images = validation_images(validation_rows, plan)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = LockedModels(study, device)
    train_labels = np.array([int(row["label_id"]) for row in train_rows])
    train = extract(load_images(train_rows), models, plan["glcm_dimensions"])
    validation = extract(val_images, models, plan["glcm_dimensions"])
    if {len(features) for features in train.values()} != {len(train_rows)}:
        raise ValueError("Số hàng đặc trưng Train khác manifest.")
    sizes = {name: values.shape[1] for name, values in train.items()}
    print(f"Train {len(train_rows)} lát | Validation {len(view_rows)} lát | chiều đặc trưng {sizes} | {device}", flush=True)

    results = {}
    for encoder, reference_name in plan["encoders"].items():
        setup = study["selected"][reference_name]
        reference = joblib.load(STUDY / setup["model"])
        variants, cases = {}, {}
        for variant, auxiliary in plan["variants"].items():
            blocks = {name: sizes[name] for name in (encoder, *auxiliary)}
            model = pipeline(reference, blocks, plan["auxiliary_squared_norm_fraction"])
            train_x = block_inputs(train, encoder, auxiliary)
            val_x = block_inputs(validation, encoder, auxiliary)
            model.fit(train_x, train_labels)
            predicted = model.predict(val_x)
            if not auxiliary and not np.array_equal(predicted, reference.predict(val_x)):
                raise ValueError(f"Embedding gốc không tái tạo dự đoán từ SVM đã khóa: {encoder}")
            name = f"{encoder}-{variant}"
            variants[variant] = persist_predictions(OUTPUT, name, view_rows, predicted)
            cases[variant] = read_manifest(OUTPUT / f"{name}-patients.csv")
            stats = variants[variant]["patient"]
            print(f"{encoder}/{variant} | {stats['samples']} ca | Accuracy {stats['accuracy']:.4%} | "
                  f"Macro F1 {stats['macro_f1']:.4%} | recall meningioma {stats['meningioma_recall']:.4%}", flush=True)
        comparisons = []
        for first, second in plan["comparisons"]:
            delta = 100 * (variants[first]["patient"]["macro_f1"] - variants[second]["patient"]["macro_f1"])
            comparisons.append({"first": first, "second": second, "macro_f1_delta_points": delta,
                                **compare_cases(cases[first], cases[second], "truth")})
        results[encoder] = {"svm_reference": reference_name, "settings": setup["settings"],
                            "variants": variants, "comparisons": comparisons}

    after = frozen_tests()
    if before != after:
        raise ValueError("Tệp Test đã thay đổi trong lúc chạy Validation.")
    write_json(OUTPUT / "results.json", {"device": str(device), "train_images": len(train_rows),
                                        "validation_images": len(view_rows), "preprocessing": plan["preprocessing"],
                                        "dimensions": sizes, "encoders": results, "tests_after": after})
    print(f"Đã đối chiếu {len(after)} SHA-256 của Test và khóa trước và sau lượt chạy.", flush=True)


if __name__ == "__main__":
    main()
