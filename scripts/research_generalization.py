"""Kiểm toán nguyên nhân lệch nguồn trên Train/Validation Figshare–Gazi."""

from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from scripts.final_model_benchmark import OUTPUT as BENCHMARK
from scripts.patient_benchmark import metrics, verified_lock, verify_images
from scripts.texture_ablation_validation import frozen_tests, load_images, validation_images
from scripts.validate_mri_preprocessing import LockedModels
from src.common import CLASSES, FIGURES, ROOT, read_json, read_manifest, sha256, write_csv, write_json
from src.data import frame, to_tensor


OUTPUT = ROOT / "experiments/RESEARCH-GENERALIZATION-V1"
SOURCES = ("Figshare", "Gazi")


def protected_files():
    saved = read_json(ROOT / "experiments/TEXTURE-ABLATION-VAL-V1/results.json")["tests_after"]
    current = frozen_tests()
    if current != saved:
        raise ValueError("Khóa hoặc kết quả Test khác mốc đối chứng đã xác minh.")
    return current


def development():
    lock, study, rows = verified_lock()
    train = [row for row in rows if row["split"] == "train"]
    val = [row for row in rows if row["split"] == "validation"]
    if {row["patient_id"] for row in train} & {row["patient_id"] for row in val}:
        raise ValueError("Trùng mã ca giữa Train và Validation.")
    verify_images((*train, *val))
    return lock, study, train, val


def patient_groups(rows):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["patient_id"]].append(index)
    return {patient: np.asarray(indices) for patient, indices in sorted(groups.items())}


def case_means(rows, features):
    groups = patient_groups(rows)
    return [rows[ids[0]] for ids in groups.values()], np.stack([features[ids].mean(axis=0) for ids in groups.values()])


def targets(rows, key="label", choices=CLASSES):
    return np.array([choices.index(row[key]) for row in rows])


def patient_metrics(y, prediction):
    precision, recall, f1, support = precision_recall_fscore_support(y, prediction, labels=range(len(CLASSES)), zero_division=0)
    return metrics(y, prediction) | {"by_class": {label: dict(precision=float(p), recall=float(r), f1=float(f), support=int(n))
                                                for label, p, r, f, n in zip(CLASSES, precision, recall, f1, support, strict=True)}}


def compare_by_source(cases):
    result = {}
    for source in sorted({row["source"] for row in cases}):
        subset = [row for row in cases if row["source"] == source]
        truth, predicted = targets(subset, "truth"), targets(subset, "prediction")
        result[source] = patient_metrics(truth, predicted)
    return result


def descriptors(image):
    gray = np.asarray(image.convert("L")) / 255.0
    height, width = gray.shape
    border = np.ones(gray.shape, dtype=bool)
    dy, dx = max(1, height // 10), max(1, width // 10)
    border[dy:height - dy, dx:width - dx] = False
    bins = np.linspace(0, 1, 17)
    features = [gray.mean(), gray.std(), (gray <= 0.03).mean(), (gray[border] <= 0.03).mean(),
                gray[border].mean(), np.abs(np.diff(gray, axis=0)).mean(), np.abs(np.diff(gray, axis=1)).mean(),
                *np.histogram(gray, bins)[0] / gray.size, *np.histogram(gray[border], bins)[0] / border.sum()]
    reduced = np.asarray(frame(image, 160).convert("L")) / 255.0
    stats = (width, height, gray.mean(), np.quantile(gray, 0.95), (gray <= 0.03).mean(), gray[border].mean(),
             np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean(),
             np.abs(np.diff(reduced, axis=0)).mean() + np.abs(np.diff(reduced, axis=1)).mean())
    return features, stats


@torch.inference_mode()
def embeddings(images, model, input_size=None):
    output = []
    for start in range(0, len(images), 32):
        batch = []
        for image in images[start:start + 32]:
            if input_size is not None:
                image = frame(image, input_size)
            batch.append(to_tensor(frame(image, model.size)))
        output.append(model.encoder(torch.stack(batch).to(model.device)).cpu().numpy())
    return np.concatenate(output)


def probe(train_rows, train, val_rows, valid, key, classes):
    y_train, y_valid = targets(train_rows, key, classes), targets(val_rows, key, classes)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1500))
    model.fit(train, y_train)
    predicted = model.predict(valid)
    if key == "label":
        return patient_metrics(y_valid, predicted)
    return {"samples": len(y_valid), "balanced_accuracy": float(balanced_accuracy_score(y_valid, predicted)),
            "auroc": float(roc_auc_score(y_valid, model.predict_proba(valid)[:, 1])),
            "confusion_matrix": confusion_matrix(y_valid, predicted, labels=range(len(classes))).tolist()}


def graphics(train_f, val_f, rows, originals, saved_predictions, names):
    directory = FIGURES / OUTPUT.name
    directory.mkdir(parents=True, exist_ok=True)
    scaler = StandardScaler().fit(train_f)
    pca = PCA(n_components=2, random_state=42).fit(scaler.transform(train_f))
    points = pca.transform(scaler.transform(val_f))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, label, categories in zip(axes, ("label", "source"), (CLASSES, SOURCES), strict=True):
        for category in categories:
            selected = np.array([row[label] == category for row in rows])
            axis.scatter(*points[selected].T, label=category, alpha=0.82, s=31)
        axis.legend(frameon=False)
        axis.set(xlabel="PC1", ylabel="PC2", title="Validation theo " + ("nhãn" if label == "label" else "nguồn"))
    figure.savefig(directory / "pca_validation.png", dpi=145)
    plt.close(figure)
    correct = [item for item in saved_predictions if item["label"] == item["prediction"]]
    wrong = [item for item in saved_predictions if item["label"] != item["prediction"]]
    lookup = dict(zip(names, originals, strict=True))
    figure, axes = plt.subplots(2, len(SOURCES), figsize=(7, 6), layout="constrained")
    picks = []
    for ax_row, subset, group in zip(axes, (correct, wrong), ("Đúng", "Sai"), strict=True):
        for ax, source in zip(ax_row, SOURCES, strict=True):
            row = next(item for item in subset if item["source"] == source)
            ax.imshow(lookup[row["path"]], cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{group} · {source}\n{row['label']} → {row['prediction']}", fontsize=10)
            ax.axis("off")
            picks.append({key: row[key] for key in ("path", "patient_id", "label", "prediction", "source")})
    figure.savefig(directory / "validation_examples.png", dpi=145)
    plt.close(figure)
    return pca.explained_variance_ratio_.tolist(), picks


def main():
    before = protected_files()
    lock, study, train_rows, original_val = development()
    stage = OUTPUT / "audit"
    stage.mkdir(parents=True, exist_ok=False)
    val_rows, valid_images = validation_images(original_val, {"preprocessing": "tighter_axial"})
    train_images = load_images(train_rows)
    torch.set_num_threads(4)
    model = LockedModels(study, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    train_emb = embeddings(train_images, model)
    val_emb = embeddings(valid_images, model)
    train_low, train_stats = zip(*(descriptors(image) for image in train_images), strict=True)
    val_low, val_stats = zip(*(descriptors(image) for image in valid_images), strict=True)
    train_cases, train_e = case_means(train_rows, train_emb)
    val_cases, val_e = case_means(val_rows, val_emb)
    _, train_d = case_means(train_rows, np.asarray(train_low))
    _, val_d = case_means(val_rows, np.asarray(val_low))
    probes = {}
    for name, (train_x, val_x) in {"embedding": (train_e, val_e), "pixel_summary": (train_d, val_d)}.items():
        all_sources = probe(train_cases, train_x, val_cases, val_x, "source", SOURCES)
        tr, va = targets(train_cases) == 0, targets(val_cases) == 0
        glioma_sources = probe([r for r, keep in zip(train_cases, tr) if keep], train_x[tr],
                               [r for r, keep in zip(val_cases, va) if keep], val_x[va], "source", SOURCES)
        probes[name] = {"source_all": all_sources, "source_glioma": glioma_sources,
                        "diagnosis": probe(train_cases, train_x, val_cases, val_x, "label", CLASSES)}
        print(name, "source glioma BA", glioma_sources["balanced_accuracy"], "diag F1", probes[name]["diagnosis"]["macro_f1"], flush=True)

    cols = ("width", "height", "mean", "p95", "dark_fraction", "edge_mean", "variation_original", "variation_160")
    original_images = load_images(original_val)
    distributions = []
    for split, selected, stats in (("train", train_rows, train_stats), ("validation_original", original_val, [descriptors(i)[1] for i in original_images]),
                                   ("validation_55", val_rows, val_stats)):
        raw = np.array(stats)
        cases, data = case_means(selected, raw)
        for source in SOURCES:
            block = data[[row["source"] == source for row in cases]]
            distributions.append({"split": split, "source": source, "cases": len(block),
                                  **dict(zip(cols, np.median(block, axis=0).tolist(), strict=True))})
    write_csv(stage / "distributions.csv", distributions[0].keys(), distributions)
    cohort_data = (("validation", BENCHMARK / "EXP-02-patients.csv"),
                   ("internal_readonly", ROOT / "experiments/PATIENT-BENCHMARK-V1/test/EXP-02-patients.csv"),
                   ("external_v1_readonly", ROOT / "experiments/EXTERNAL-MRI-V1/test/EXP-02-patients.csv"),
                   ("external_v2_readonly", ROOT / "experiments/EXTERNAL-MRI-V2/test/tighter_axial/EXP-02-patients.csv"))
    matrices = {}
    for name, path in cohort_data:
        rows = read_manifest(path)
        matrices[name] = compare_by_source([row | {"truth": row.get("truth", row.get("label"))} for row in rows])
    predictions = read_manifest(BENCHMARK / "EXP-02-images.csv")
    variance, samples = graphics(train_e, val_e, val_cases, valid_images, predictions, [row["path"] for row in val_rows])
    np.savez_compressed(stage / "embeddings.npz", train=train_emb, validation=val_emb)
    after = protected_files()
    if before != after:
        raise ValueError("Tệp đã khóa thay đổi.")
    write_json(stage / "results.json", {"device": str(model.device), "lock_sha256": sha256(lock),
                                       "validation_manifest_sha256": sha256(BENCHMARK / "validation_manifest.csv"),
                                       "cases_by_source_and_label": {split: dict(Counter(f"{r['source']}/{r['label']}" for r in cases))
                                                                      for split, cases in (("train", train_cases), ("validation", val_cases))},
                                       "probes": probes, "pca_variance": variance, "examples": samples,
                                       "matrices": matrices, "tests_after": after})
    print(f"Hoàn tất {len(val_cases)} ca Validation; {len(after)} SHA-256 Test khớp.", flush=True)


if __name__ == "__main__":
    main()
