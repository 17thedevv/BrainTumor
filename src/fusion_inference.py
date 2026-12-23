"""Suy luận ba nhánh trên cùng ảnh với checkpoint đã lưu."""

from copy import copy
from dataclasses import dataclass
from itertools import combinations
from math import prod
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.ndimage import binary_erosion
from skimage.feature import graycomatrix, hog

from src.common import CLASSES, ROOT, read_json, sha256
from src.data import frame
from src.feature_fusion import build_encoder, texture_features
from src.inference import gradcam_map, heat_overlay
from src.train import load_checkpoint


LOCK = ROOT / "configs" / "feature_fusion_test_lock.json"
GLCM_DISTANCES = (1, 3)
GLCM_ANGLES = (0, 45, 90, 135)
GLCM_PROPERTIES = ("Contrast", "Homogeneity", "Energy", "Correlation")
GLCM_SHAPE = (len(GLCM_PROPERTIES), len(GLCM_DISTANCES), len(GLCM_ANGLES))
GLCM_FEATURES = prod(GLCM_SHAPE)
SVM_PAIRS = tuple(combinations(range(len(CLASSES)), 2))
CAM_THRESHOLD = 0.6


@dataclass(frozen=True)
class BranchCheckpoint:
    method: str
    path: Path
    sha256: str
    dimensions: int


@dataclass(frozen=True)
class FusionSelection:
    name: str
    size: int
    train_images: int
    seed: int
    manifest_sha256: str
    validation_f1: float
    encoder_path: Path
    svm_path: Path
    encoder_sha256: str
    svm_sha256: str
    comparisons: tuple[BranchCheckpoint, ...]


def locked_selection():
    lock = read_json(LOCK)
    report_name = lock["validation_report"]
    report_path = ROOT / report_name
    if sha256(report_path) != lock["sha256"][report_name]:
        raise ValueError("Báo cáo Validation khác bản đã khóa.")
    report = read_json(report_path)
    methods = report["best_by_method"]
    texture, cnn, fusion = (methods[method] for method in ("texture", "cnn", "fusion"))
    encoder = report_path.parent / fusion["encoder"]
    svm = report_path.parent / fusion["checkpoint"]
    manifest_hash = lock["sha256"][lock["training_manifest"]]
    if (
        fusion["trial"] != lock["selected"] or report["config"]["seed"] != lock["seed"]
        or fusion["c"] != lock["svm_c"] or fusion["macro_f1"] != lock["validation_macro_f1"]
        or report["manifest_sha256"] != manifest_hash or report["train_images"] != lock["train_images"]
        or fusion["encoder_sha256"] != lock["sha256"][encoder.relative_to(ROOT).as_posix()]
        or fusion["checkpoint_sha256"] != lock["sha256"][svm.relative_to(ROOT).as_posix()]
        or cnn["trial"] != fusion["trial"] or cnn["encoder"] != fusion["encoder"]
        or cnn["encoder_sha256"] != fusion["encoder_sha256"]
        or texture["dimensions"] + cnn["dimensions"] != fusion["dimensions"]
    ):
        raise ValueError("Cấu hình suy luận khác bản đã khóa.")
    comparisons = tuple(
        BranchCheckpoint(method, report_path.parent / entry["checkpoint"], entry["checkpoint_sha256"],
                         entry["dimensions"])
        for method, entry in (("texture", texture), ("cnn", cnn))
    )
    return FusionSelection(
        lock["selected"], report["config"]["image_size"], report["train_images"], lock["seed"],
        manifest_hash, fusion["macro_f1"], encoder, svm,
        fusion["encoder_sha256"], fusion["checkpoint_sha256"], comparisons,
    )


def prepare_image(image, size):
    # Giữ phép tính của load_split trong src/feature_fusion.py tại mốc đã khóa.
    gray = np.asarray(frame(image, size).convert("L"), dtype=np.float32)
    span = float(np.ptp(gray))
    if span == 0:
        raise ValueError("Ảnh đồng màu sau tiền xử lý. Hãy chọn ảnh MRI khác.")
    return np.round((gray - gray.min()) * (255 / span)).astype(np.uint8)


def hog_preview(gray):
    # Dùng cùng tham số HOG đã khóa, chỉ bật thêm ảnh minh họa.
    _, preview = hog(gray, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
    peak = float(preview.max())
    if peak > 0:
        preview = np.rint(preview * (255 / peak))
    return preview.astype(np.uint8)


def glcm_preview(gray, distance, angle):
    return graycomatrix(
        gray // 16, [distance], [np.deg2rad(angle)], levels=16, symmetric=True, normed=True,
    )[:, :, 0, 0]


def load_svm(path, checksum):
    if sha256(path) != checksum:
        raise ValueError("Checksum checkpoint khác bản đã khóa.")
    svm = joblib.load(path)
    if svm.classes_.tolist() != list(range(len(CLASSES))):
        raise ValueError("Thứ tự lớp của SVM không tương thích.")
    return svm


class FusionPredictor:
    def __init__(self, selection):
        self.selection = selection
        if sha256(selection.encoder_path) != selection.encoder_sha256:
            raise ValueError("Checksum checkpoint khác bản đã khóa.")
        checkpoint = load_checkpoint(selection.encoder_path)
        if (
            checkpoint["trial"]["id"] != selection.name or checkpoint["image_size"] != selection.size
            or checkpoint["manifest_sha256"] != selection.manifest_sha256
            or tuple(checkpoint["classes"]) != CLASSES
        ):
            raise ValueError("Encoder không khớp cấu hình đã khóa.")
        self.encoder = build_encoder(selection.size).eval()
        self.encoder.load_state_dict(checkpoint["encoder"])
        self.svm = load_svm(selection.svm_path, selection.svm_sha256)
        self.comparisons = {}
        for branch in selection.comparisons:
            try:
                pipeline = load_svm(branch.path, branch.sha256)
                if pipeline.n_features_in_ == branch.dimensions:
                    self.comparisons[branch.method] = pipeline
            except (OSError, RuntimeError, ValueError, AttributeError):
                # Giữ khả năng chạy Fusion nếu một đối chứng cục bộ chưa sẵn sàng.
                continue

    def predict(self, image):
        gray = prepare_image(image, self.selection.size)
        texture = texture_features(gray[None])
        tensor = torch.as_tensor(gray, dtype=torch.float32)[None, None] / 255
        with torch.inference_mode():
            embedding = self.encoder(tensor).numpy()
        features = np.column_stack((texture, embedding))
        prediction = int(self.svm.predict(features)[0])
        branch_features = {"texture": texture, "cnn": embedding}
        comparison = {method: int(pipeline.predict(branch_features[method])[0])
                      for method, pipeline in self.comparisons.items()}
        comparison["fusion"] = prediction
        return {
            "prediction": prediction, "predictions": comparison, "image": gray,
            "texture": texture[0], "embedding": embedding[0],
        }

    def svm_details(self, result):
        features = np.concatenate((result["texture"], result["embedding"]))[None]
        scaler = self.svm.named_steps["standardscaler"]
        scaled = scaler.transform(features)
        # Đọc điểm từng cặp mà không đổi cấu hình của SVC dùng chung.
        pairwise = copy(self.svm.named_steps["svc"])
        pairwise.decision_function_shape = "ovo"
        margins = pairwise.decision_function(scaled)[0]
        votes = [0] * len(CLASSES)
        comparisons = []
        for (left, right), margin in zip(SVM_PAIRS, margins, strict=True):
            winner = left if margin > 0 else right
            votes[winner] += 1
            comparisons.append({"left": left, "right": right, "margin": float(margin), "winner": winner})
        if votes.index(max(votes)) != result["prediction"]:
            raise ValueError("Phiếu theo cặp không khớp nhãn SVM đã trả.")

        contrast_index = result["texture"].size - GLCM_FEATURES
        return {
            "votes": votes, "comparisons": comparisons, "feature_count": features.shape[1],
            "contrast": {
                "raw": float(features[0, contrast_index]), "scaled": float(scaled[0, contrast_index]),
                "mean": float(scaler.mean_[contrast_index]), "scale": float(scaler.scale_[contrast_index]),
            },
        }

    def gradcam(self, result, opponent):
        """Lấy gradient điểm SVM của cặp lớp qua các đặc trưng CNN."""
        target = result["prediction"]
        if opponent == target or opponent not in range(len(CLASSES)):
            raise ValueError("Hãy chọn một lớp đối chiếu khác nhãn dự đoán.")
        gray = result["image"]
        pair = tuple(sorted((target, opponent)))
        pair_index = SVM_PAIRS.index(pair)
        direction = 1 if target == pair[0] else -1
        scaler = self.svm.named_steps["standardscaler"]
        svm = self.svm.named_steps["svc"]
        texture_count = result["texture"].size
        texture_scaled = scaler.transform(np.concatenate((result["texture"], result["embedding"]))[None])[
            0, :texture_count
        ]
        weights = svm.coef_[pair_index]
        fixed_score = weights[:texture_count] @ texture_scaled + svm.intercept_[pair_index]
        cnn_weights = torch.tensor(weights[texture_count:])
        cnn_mean = torch.as_tensor(scaler.mean_[texture_count:])
        cnn_scale = torch.as_tensor(scaler.scale_[texture_count:])

        with torch.enable_grad():
            tensor = (torch.as_tensor(gray, dtype=torch.float32)[None, None] / 255).requires_grad_(True)
            # Tầng tích chập cuối sau ReLU, ngay trước AvgPool.
            activation = self.encoder[:5](tensor)
            embedding = self.encoder[5:](activation)[0]
            cnn_scaled = (embedding - cnn_mean) / cnn_scale
            score = direction * (torch.dot(cnn_weights, cnn_scaled) + float(fixed_score))
            heat = gradcam_map(score, activation, gray.shape)

        region = heat >= CAM_THRESHOLD
        boundary = region & ~binary_erosion(region)
        overlay = heat_overlay(gray[..., None], heat)
        overlay[boundary] = (164, 255, 237)
        return {"heat": heat, "overlay": overlay, "margin": float(score.detach()), "has_region": bool(region.any())}
