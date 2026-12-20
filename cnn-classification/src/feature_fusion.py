"""Thí nghiệm Feature Fusion trên Train và Validation của manifest MRI."""

import os
import platform
import time
from importlib.metadata import version

import joblib
import numpy as np
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, hog
from sklearn.metrics import confusion_matrix, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn

from src.common import CLASSES, DATA, read_manifest, sha256, write_csv, write_json
from src.data import frame
from src.train import save_checkpoint, scores, seed_all


METHODS = ("texture", "cnn", "fusion")
LABEL_IDS = range(len(CLASSES))


def load_split(rows, size):
    images = []
    for row in rows:
        if CLASSES[int(row["label_id"])] != row["label"]:
            raise ValueError(f"Nhãn sai trong manifest: {row['path']}")
        with Image.open(DATA / row["path"]) as image:
            gray = np.asarray(frame(image, size).convert("L"), dtype=np.float32)
        span = float(np.ptp(gray))
        if span == 0:
            raise ValueError(f"Ảnh đồng màu sau tiền xử lý: {row['path']}")
        images.append(np.round((gray - gray.min()) * (255 / span)).astype(np.uint8))
    targets = np.array([int(row["label_id"]) for row in rows], dtype=np.int64)
    if np.unique(targets).tolist() != list(LABEL_IDS):
        raise ValueError("Tập dữ liệu phải có đủ bốn nhãn.")
    return np.stack(images), targets


def texture_features(images):
    features = []
    for image in images:
        matrix = graycomatrix(
            image // 16, [1, 3], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
            levels=16, symmetric=True, normed=True,
        )
        glcm = [graycoprops(matrix, name).ravel()
                for name in ("contrast", "homogeneity", "energy", "correlation")]
        gradient = hog(image, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
        features.append(np.concatenate([gradient, *glcm]))
    return np.stack(features).astype(np.float32)


def build_encoder(image_size):
    if image_size < 24 or image_size % 6:
        raise ValueError("Cỡ ảnh phải là bội số của 6 và từ 24 pixel trở lên.")
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.AvgPool2d(image_size // 6),
        nn.Flatten(), nn.Linear(144, 32), nn.ReLU(),
    )


def fixed_class_counts(config, stage=None):
    counts = config.get("class_weight_counts")
    if counts is None:
        return None
    scope = config.get("class_weight_scope", "both")
    if scope not in ("both", "cnn", "svm"):
        raise ValueError("Phạm vi trọng số cố định phải là both, cnn hoặc svm.")
    if stage is not None and scope not in ("both", stage):
        return None
    if not isinstance(counts, dict) or set(counts) != set(CLASSES) or any(
        type(value) is not int or value <= 0 for value in counts.values()
    ):
        raise ValueError("Số mẫu tham chiếu phải là số nguyên dương cho cả bốn lớp.")
    return [counts[label] for label in CLASSES]


def train_encoder(images, labels, valid_images, valid_labels, config, trial):
    seed_all(config["seed"])
    device = images.device
    encoder = build_encoder(config["image_size"])
    network = nn.Sequential(encoder, nn.Linear(32, len(CLASSES))).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=config["learning_rate"])
    fixed = fixed_class_counts(config, "cnn")
    if fixed is not None:
        counts = torch.tensor(fixed, device=device, dtype=torch.float32)
        weights = sum(fixed) / (len(CLASSES) * counts)
        print(f"{trial['id']} | Trọng số CNN {dict(zip(CLASSES, weights.tolist(), strict=True))}", flush=True)
    else:
        counts = torch.bincount(labels, minlength=len(CLASSES)).float()
        weights = len(labels) / (len(CLASSES) * counts) if trial["class_balanced"] else None
    objective = nn.CrossEntropyLoss(weight=weights)
    validation_target = valid_labels.cpu().numpy()
    generator = torch.Generator().manual_seed(config["seed"])
    batch_size = config["batch_size"]
    history = []

    for epoch in range(1, trial["epochs"] + 1):
        network.train()
        numerator = torch.zeros((), device=device)
        denominator = torch.zeros((), device=device)
        for ids in torch.randperm(len(labels), generator=generator).split(batch_size):
            target = labels[ids]
            optimizer.zero_grad(set_to_none=True)
            loss = objective(network(images[ids]), target)
            loss.backward()
            optimizer.step()
            normalizer = weights[target].sum() if weights is not None else len(ids)
            numerator += loss.detach() * normalizer
            denominator += normalizer
        network.eval()
        with torch.inference_mode():
            predicted = torch.cat([network(batch).argmax(1) for batch in valid_images.split(batch_size)])
        epoch_row = {"epoch": epoch, "train_loss": float(numerator / denominator),
                     **scores(validation_target, predicted.cpu().numpy())}
        history.append(epoch_row)
        print(f"{trial['id']} epoch {epoch:02d}/{trial['epochs']:02d} | "
              f"loss {epoch_row['train_loss']:.4f} | Macro F1 đầu CNN {epoch_row['macro_f1']:.4f}",
              flush=True)
    return network, history


def fit_svm(method, trial_id, train, validation, targets, valid_targets, config, output, rows, encoder_path=None):
    candidates = []
    best = best_model = best_prediction = None
    fixed = fixed_class_counts(config, "svm")
    class_weight = "balanced" if fixed is None else {
        index: sum(fixed) / (len(CLASSES) * count) for index, count in enumerate(fixed)
    }
    for c in config["svm_c"]:
        estimator = make_pipeline(StandardScaler(), SVC(C=c, kernel="linear", class_weight=class_weight,
                                                         cache_size=512))
        estimator.fit(train, targets)
        predicted = estimator.predict(validation)
        candidate = {"c": c, **scores(valid_targets, predicted)}
        candidates.append(candidate)
        if best is None or candidate["macro_f1"] > best["macro_f1"]:
            best, best_model, best_prediction = candidate, estimator, predicted

    name = f"{method}-{trial_id}"
    checkpoint = output / f"{name}.joblib"
    joblib.dump(best_model, checkpoint)
    predictions = output / f"{name}-validation.csv"
    write_csv(predictions, ("path", "label", "prediction"), (
        {"path": row["path"], "label": row["label"], "prediction": CLASSES[prediction]}
        for row, prediction in zip(rows, best_prediction, strict=True)
    ))
    print(f"{name} | C {best['c']:g} | Macro F1 Validation {best['macro_f1']:.4f}", flush=True)
    return {
        "method": method, "trial": trial_id, **best, "candidates": candidates,
        "dimensions": train.shape[1], "checkpoint": checkpoint.name, "checkpoint_sha256": sha256(checkpoint),
        "encoder": encoder_path.name if encoder_path else None,
        "encoder_sha256": sha256(encoder_path) if encoder_path else None,
        "predictions": predictions.name,
        "recall": dict(zip(CLASSES, recall_score(valid_targets, best_prediction, labels=list(LABEL_IDS),
                                                 average=None).tolist())),
        "confusion_matrix": confusion_matrix(valid_targets, best_prediction, labels=list(LABEL_IDS)).tolist(),
    }


def prepare_validation_inputs(manifest, size):
    train_rows = read_manifest(manifest, "train")
    valid_rows = read_manifest(manifest, "validation")
    train_groups = {row["group_id"] for row in train_rows}
    if train_groups.intersection(row["group_id"] for row in valid_rows):
        raise ValueError("Trùng cụm giữa Train và Validation.")

    train_images, train_labels = load_split(train_rows, size)
    valid_images, valid_labels = load_split(valid_rows, size)
    train_inputs = {image.tobytes() for image in train_images}
    if any(image.tobytes() in train_inputs for image in valid_images):
        raise ValueError(f"Trùng đầu vào {size} × {size} giữa Train và Validation.")
    train_texture = texture_features(train_images)
    valid_texture = texture_features(valid_images)
    return train_images, train_labels, train_texture, valid_images, valid_labels, valid_texture, valid_rows


def run_validation(config, manifest, output, device, input_cache=None):
    """Huấn luyện ba nhánh và ghi kết quả Validation vào một thư mục chạy mới."""
    started = time.perf_counter()
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Kernel Jupyter hiện tại chưa có PyTorch CUDA.")
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    manifest_hash = sha256(manifest)
    size = config["image_size"]
    cache = {} if input_cache is None else input_cache
    cache_key = manifest_hash, size
    if cache_key not in cache:
        print(f"Chuẩn bị ảnh {size} × {size} và trích HOG + GLCM.", flush=True)
        cache[cache_key] = prepare_validation_inputs(manifest, size)
    else:
        print(f"Dùng lại đặc trưng đầu vào {size} × {size} trong bộ nhớ.", flush=True)
    train_images, train_labels, train_texture, valid_images, valid_labels, valid_texture, valid_rows = cache[cache_key]
    print(f"{device} | Train {len(train_labels)} | Validation {len(valid_labels)} | ảnh {size} × {size}", flush=True)
    fixed_inputs = config, output, valid_rows
    results = [fit_svm("texture", "HOG-GLCM", train_texture, valid_texture,
                       train_labels, valid_labels, *fixed_inputs)]

    train_tensor = torch.as_tensor(train_images, device=device, dtype=torch.float32).unsqueeze(1) / 255
    valid_tensor = torch.as_tensor(valid_images, device=device, dtype=torch.float32).unsqueeze(1) / 255
    train_target = torch.as_tensor(train_labels, device=device)
    valid_target = torch.as_tensor(valid_labels, device=device)
    history = {}
    for trial in config["cnn_trials"]:
        model, history[trial["id"]] = train_encoder(train_tensor, train_target, valid_tensor, valid_target,
                                                    config, trial)
        write_json(output / "history.json", history)
        encoder_path = output / f"{trial['id']}.pt"
        save_checkpoint(encoder_path, {"trial": trial, "manifest_sha256": manifest_hash, "classes": CLASSES,
                                       "image_size": size, "encoder": model[0].state_dict()})
        with torch.inference_mode():
            train_embeddings = np.concatenate([model[0](batch).cpu().numpy()
                                               for batch in train_tensor.split(config["batch_size"])])
            valid_embeddings = np.concatenate([model[0](batch).cpu().numpy()
                                               for batch in valid_tensor.split(config["batch_size"])])
        results.append(fit_svm("cnn", trial["id"], train_embeddings, valid_embeddings,
                               train_labels, valid_labels, *fixed_inputs, encoder_path=encoder_path))
        results.append(fit_svm("fusion", trial["id"], np.column_stack((train_texture, train_embeddings)),
                               np.column_stack((valid_texture, valid_embeddings)), train_labels, valid_labels,
                               *fixed_inputs, encoder_path=encoder_path))

    if sha256(manifest) != manifest_hash:
        raise RuntimeError("Manifest đã thay đổi trong lúc huấn luyện.")
    report = {
        "manifest_sha256": manifest_hash, "module_sha256": sha256(__file__), "config": config,
        "classes": CLASSES, "train_images": len(train_labels), "validation_images": len(valid_rows),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python": platform.python_version(),
        "libraries": {name: version(name) for name in ("torch", "scikit-image", "scikit-learn", "numpy", "Pillow")},
        "seconds": time.perf_counter() - started, "trials": results,
        "best_by_method": {method: max((row for row in results if row["method"] == method),
                                       key=lambda row: row["macro_f1"]) for method in METHODS},
    }
    write_json(output / "validation.json", report)
    return report
