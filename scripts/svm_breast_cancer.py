"""Bài thực hành LinearSVC trên bộ dữ liệu Breast Cancer Wisconsin."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix, roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "metrics" / "svm_breast_cancer.json"
FIGURES = ROOT / "reports" / "figures"
CHECKPOINT = ROOT / "experiments" / "SVM-BREAST-CANCER" / "selected_model.joblib"
SEED = 42
C_VALUES = (0.01, 0.1, 1.0, 10.0)


def pipeline(c_value):
    return make_pipeline(
        StandardScaler(),
        LinearSVC(C=c_value, dual="auto", max_iter=20000, random_state=SEED),
    )


def main():
    data = load_breast_cancer()
    # Trong sklearn: 0=malignant, 1=benign. Mã hóa malignant thành lớp dương.
    y = (data.target == 0).astype(int)
    indices = np.arange(len(y))
    train_val_idx, test_idx = train_test_split(
        indices, test_size=0.2, stratify=y, random_state=SEED,
    )
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.2, stratify=y[train_val_idx], random_state=SEED,
    )

    candidates = []
    for c_value in C_VALUES:
        model = pipeline(c_value)
        model.fit(data.data[train_idx], y[train_idx])
        pred = model.predict(data.data[val_idx])
        scores = model.decision_function(data.data[val_idx])
        candidates.append({
            "C": c_value,
            "validation_accuracy": float(accuracy_score(y[val_idx], pred)),
            "validation_roc_auc": float(roc_auc_score(y[val_idx], scores)),
        })
    # Quy tắc chọn được xác định trước: ROC-AUC validation, rồi accuracy, rồi C nhỏ hơn.
    chosen = max(candidates, key=lambda row: (row["validation_roc_auc"], row["validation_accuracy"], -row["C"]))

    # Khóa C và lưu checkpoint trước khi đọc dự đoán trên test.
    final_model = pipeline(chosen["C"])
    final_model.fit(data.data[train_val_idx], y[train_val_idx])
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump(final_model, CHECKPOINT)

    test_pred = final_model.predict(data.data[test_idx])
    test_scores = final_model.decision_function(data.data[test_idx])
    matrix = confusion_matrix(y[test_idx], test_pred, labels=[0, 1])
    weights = final_model.named_steps["linearsvc"].coef_[0]
    top_idx = np.argsort(np.abs(weights))[::-1][:10]
    margins = []
    for row in candidates:
        candidate = pipeline(row["C"])
        candidate.fit(data.data[train_idx], y[train_idx])
        norm = float(np.linalg.norm(candidate.named_steps["linearsvc"].coef_[0]))
        margins.append({"C": row["C"], "margin_1_over_norm_w": float(1 / norm)})

    result = {
        "dataset": "Breast Cancer Wisconsin (scikit-learn load_breast_cancer)",
        "seed": SEED,
        "split_counts": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
        "positive_class": "malignant",
        "selection_metric": "validation ROC-AUC; tie-break validation accuracy then smaller C",
        "candidates": candidates,
        "margins": margins,
        "selected_C": chosen["C"],
        "checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(),
        "test": {
            "accuracy": float(accuracy_score(y[test_idx], test_pred)),
            "roc_auc": float(roc_auc_score(y[test_idx], test_scores)),
            "confusion_matrix_labels": ["benign", "malignant"],
            "confusion_matrix": matrix.tolist(),
        },
        "top10_features_by_abs_w": [
            {"feature": data.feature_names[i], "w": float(weights[i]), "abs_w": float(abs(weights[i]))}
            for i in top_idx
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay(matrix, display_labels=["Lành tính", "Ác tính"]).plot(
        ax=axes[0], colorbar=False, cmap="Blues",
    )
    axes[0].set_title("Ma trận nhầm lẫn — tập test")
    axes[0].set_xlabel("Nhãn dự đoán")
    axes[0].set_ylabel("Nhãn thực tế")
    fpr, tpr, _ = roc_curve(y[test_idx], test_scores)
    axes[1].plot(fpr, tpr, label=f"ROC-AUC = {result['test']['roc_auc']:.3f}")
    axes[1].plot([0, 1], [0, 1], "--", color="gray")
    axes[1].set(xlabel="Tỷ lệ dương tính giả", ylabel="Tỷ lệ dương tính thật", title="ROC — tập test")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "svm_breast_cancer_test.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    top = result["top10_features_by_abs_w"][::-1]
    ax.barh([row["feature"] for row in top], [row["w"] for row in top], color="#3b82f6")
    ax.set(xlabel="Trọng số w (dữ liệu đã chuẩn hóa)", title="10 đặc trưng có |w| lớn nhất")
    fig.tight_layout()
    fig.savefig(FIGURES / "svm_breast_cancer_top10.png", dpi=160)
    plt.close(fig)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
