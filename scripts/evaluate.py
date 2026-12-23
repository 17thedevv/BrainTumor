import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from scripts.freeze import validate_lock
from src.common import CLASSES, DATA, FIGURES, METRICS, ROOT, read_json, read_manifest, write_csv, write_json
from src.data import make_loader
from src.inference import restore_model

NAMES = {"EXP-01": "Custom CNN", "EXP-02": "ResNet18", "EXP-03": "EfficientNet-B0"}


def line_plots(history, experiment):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, metric, title in zip(axes, ("loss", "accuracy"), ("Cross-entropy", "Accuracy"), strict=True):
        for split, label in (("train", "Train"), ("validation", "Validation")):
            axis.plot([row["epoch"] for row in history], [row[split][metric] for row in history],
                      marker="o", label=label)
        axis.set(xlabel="Epoch", title=title)
        axis.legend()
    figure.suptitle(NAMES[experiment])
    figure.savefig(FIGURES / f"{experiment}_learning.png", dpi=150)
    plt.close(figure)


def confusion_plot(matrix, experiment):
    figure, axis = plt.subplots(figsize=(6, 5), layout="constrained")
    graphic = axis.imshow(matrix, cmap="Blues")
    for (row, col), count in np.ndenumerate(matrix):
        axis.text(col, row, str(count), ha="center", va="center",
                  color="white" if count > matrix.max() / 2 else "#12304A")
    axis.set(
        xlabel="Dự đoán", ylabel="Nhãn gốc", title=NAMES[experiment],
        xticks=range(4), yticks=range(4), xticklabels=CLASSES, yticklabels=CLASSES,
    )
    figure.colorbar(graphic, ax=axis, label="Số ảnh")
    figure.savefig(FIGURES / f"{experiment}_confusion.png", dpi=150)
    plt.close(figure)


def benchmark(checkpoint):
    model, _, _ = restore_model(checkpoint)
    image = torch.zeros(1, 3, 224, 224)
    timings = []
    with torch.inference_mode():
        for _ in range(12):
            model(image)
        for _ in range(80):
            start = time.perf_counter_ns()
            model(image)
            timings.append((time.perf_counter_ns() - start) / 1e6)
    return {"median_ms": float(np.median(timings)), "p95_ms": float(np.percentile(timings, 95)),
            "threads": torch.get_num_threads(), "iterations": len(timings)}


def evaluate(candidate, rows, loader, device):
    experiment = candidate["id"]
    checkpoint = ROOT / candidate["checkpoint"]
    model, _, _ = restore_model(checkpoint)
    model.to(device)
    truth, probabilities = [], []
    with torch.inference_mode():
        for images, labels in loader:
            truth.extend(labels.tolist())
            probabilities.append(model(images.to(device)).softmax(dim=1).cpu().numpy())
    probability = np.concatenate(probabilities)
    prediction = probability.argmax(axis=1)
    report = classification_report(truth, prediction, labels=range(4), target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(truth, prediction, labels=range(4))
    predictions = [
        {"path": row["path"], "truth": CLASSES[actual], "prediction": CLASSES[int(guess)],
         **{f"p_{name}": float(p) for name, p in zip(CLASSES, probs, strict=True)}}
        for row, actual, guess, probs in zip(rows, truth, prediction, probability, strict=True)
    ]
    write_csv(METRICS / f"{experiment}_predictions.csv",
              ("path", "truth", "prediction", *(f"p_{name}" for name in CLASSES)), predictions)
    history = read_json(ROOT / "experiments" / experiment / "history.json")
    best = history[candidate["best_epoch"] - 1]
    metadata = read_json(ROOT / "experiments" / experiment / "run.json")
    wrong = [(int(count), CLASSES[row], CLASSES[col]) for (row, col), count in np.ndenumerate(matrix)
             if row != col and count]
    metrics = {
        "experiment": experiment, "architecture": NAMES[experiment], "test_images": len(rows),
        "accuracy": float(np.mean(prediction == truth)),
        "macro_precision": report["macro avg"]["precision"], "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {name: report[name] for name in CLASSES},
        "roc_auc_ovr_macro": float(roc_auc_score(truth, probability, multi_class="ovr", average="macro")),
        "confusion_matrix": matrix.tolist(),
        "most_frequent_errors": [
            {"truth": actual, "prediction": guess, "count": count}
            for count, actual, guess in sorted(wrong, reverse=True)[:5]
        ],
        "best_epoch": candidate["best_epoch"], "best_epoch_train": best["train"],
        "best_epoch_validation": best["validation"], "device_test": str(device),
        "checkpoint_mib": checkpoint.stat().st_size / 2**20,
        "total_parameters": metadata["parameters"], "trainable_parameters": metadata["trainable_parameters"],
        "training_seconds": sum(item["seconds"] for item in history),
        "peak_vram_mib": max((item["peak_vram_mib"] or 0 for item in history)) or None,
        "train_epochs": len(history), "cpu_forward": benchmark(checkpoint),
    }
    write_json(METRICS / f"{experiment}_test.json", metrics)
    line_plots(history, experiment)
    confusion_plot(matrix, experiment)
    print(f"{experiment} | test accuracy {metrics['accuracy']:.4f} | macro F1 {metrics['macro_f1']:.4f}", flush=True)
    return metrics, predictions


def comparison_plot(metrics):
    panels = (
        ("Accuracy test", [row["accuracy"] for row in metrics], True),
        ("Macro F1 test", [row["macro_f1"] for row in metrics], True),
        ("Checkpoint (MiB)", [row["checkpoint_mib"] for row in metrics], False),
        ("CPU forward p50 (ms)", [row["cpu_forward"]["median_ms"] for row in metrics], False),
    )
    figure, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for axis, (title, values, ratio) in zip(axes.flat, panels, strict=True):
        bars = axis.bar([row["architecture"] for row in metrics], values, color=["#278F84", "#337DA8", "#C4803C"])
        axis.bar_label(bars, labels=[f"{value:.2%}" if ratio else f"{value:.2f}" for value in values], padding=4)
        axis.set_title(title)
        axis.set_ylim(0, 1.1 if ratio else max(values) * 1.25)
    figure.savefig(FIGURES / "comparison.png", dpi=160)
    plt.close(figure)


def error_gallery(predictions, experiment):
    wrong = sorted((row for row in predictions if row["prediction"] != row["truth"]),
                   key=lambda row: row[f"p_{row['prediction']}"], reverse=True)
    selected = []
    for label in CLASSES:
        selected.extend([row for row in wrong if row["truth"] == label][:2])
    if not selected:
        return
    figure, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
    for index, axis in enumerate(axes.flat):
        axis.axis("off")
        if index >= len(selected):
            continue
        row = selected[index]
        with Image.open(DATA / row["path"]) as source:
            axis.imshow(ImageOps.exif_transpose(source), cmap="gray")
        confidence = row[f'p_{row["prediction"]}']
        axis.set_title(f'{row["truth"]} → {row["prediction"]}\nsoftmax {confidence:.1%}', fontsize=10)
    figure.suptitle(f"Dự đoán sai có điểm softmax cao · {NAMES[experiment]}")
    figure.savefig(FIGURES / "test_errors.png", dpi=145)
    plt.close(figure)


def main():
    selection = validate_lock()
    torch.set_num_threads(4)
    rows = read_manifest(split="test")
    loader = make_loader(rows, 16)
    FIGURES.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = []
    for candidate in selection["candidates"]:
        metrics, predictions = evaluate(candidate, rows, loader, device)
        summary.append(metrics)
        if candidate["id"] == selection["winner"]:
            error_gallery(predictions, candidate["id"])
    write_json(METRICS / "comparison.json", {
        "winner_from_validation": selection["winner"], "manifest_sha256": selection["manifest_sha256"],
        "models": summary,
    })
    comparison_plot(summary)


if __name__ == "__main__":
    main()
