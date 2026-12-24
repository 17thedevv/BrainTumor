"""Đối chiếu chiều và cân khối của HOG/GLCM với embedding đã khóa."""

import math
from time import perf_counter_ns

import joblib
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits
import torch

from scripts.final_model_benchmark import OUTPUT as BENCHMARK, compare_cases
from scripts.patient_benchmark import OUTPUT as STUDY, persist_predictions
from scripts.research_generalization import OUTPUT, case_means, development, patient_metrics, protected_files, targets
from scripts.research_controlled import PLAN
from scripts.texture_ablation_validation import extract, load_images, validation_images
from scripts.validate_mri_preprocessing import LockedModels
from src.common import ROOT, read_json, read_manifest, sample_rows, sha256, write_json
from src.data import frame, to_tensor
from src.feature_fusion import texture_features
from src.fusion_inference import prepare_image


def normalized(train, valid, mode, components, seed):
    scaler = StandardScaler().fit(train)
    a, b = scaler.transform(train), scaler.transform(valid)
    reduce = None
    if mode == "pca":
        reduce = PCA(n_components=components, random_state=seed, svd_solver="randomized").fit(a)
        a, b = reduce.transform(a), reduce.transform(b)
    return normalize(a), normalize(b), (scaler, reduce)


@torch.inference_mode()
def predict_cpu(models, image, encoder, classifier, embedding_scaler, weight=1.0, blocks=()):
    if encoder == "compact" or blocks:
        gray = prepare_image(image, models.compact_size)
    if encoder == "compact":
        embedding = models.compact(torch.from_numpy(gray[None, None]).float() / 255).numpy()
    else:
        embedding = models.encoder(to_tensor(frame(image, models.size)).unsqueeze(0)).numpy()
    values = [embedding_scaler.transform(embedding)]
    if blocks:
        texture = texture_features(gray[None]) if len(blocks) == 2 else hog(
            gray, pixels_per_cell=(8, 8), cells_per_block=(2, 2)
        )[None].astype(np.float32)
        ranges = (texture[:, :-32], texture[:, -32:]) if len(blocks) == 2 else (texture,)
        for block, (scale, reduce) in zip(ranges, blocks, strict=True):
            scaled = scale.transform(block)
            values.append(weight * normalize(scaled if reduce is None else reduce.transform(scaled)))
    return int(classifier.predict(np.column_stack(values))[0])


def measure_cpu(predict, samples, expected):
    for image in samples[:4]:
        predict(image)
    milliseconds, guesses = [], []
    for image in samples:
        start = perf_counter_ns()
        guesses.append(predict(image))
        milliseconds.append((perf_counter_ns() - start) / 1_000_000)
    return {"p50": float(np.median(milliseconds)), "p95": float(np.percentile(milliseconds, 95)),
            "samples": len(samples), "cpu_matches": int(np.sum(np.asarray(guesses) == expected))}


def similarity(rows, blocks):
    distances = {}
    for name, block in blocks.items():
        _, data = case_means(rows, normalize(block))
        distances[name] = pdist(data, metric="euclidean")
    names = tuple(distances)
    return {f"{a}/{b}": float(spearmanr(distances[a], distances[b]).statistic)
            for i, a in enumerate(names) for b in names[i + 1:]}


def main():
    plan = read_json(PLAN)
    before = protected_files()
    lock, study, train_rows, val_rows = development()
    out = OUTPUT / "fusion"
    out.mkdir(parents=True, exist_ok=False)
    val_rows, val_images = validation_images(val_rows, plan)
    torch.set_num_threads(4)
    model = LockedModels(study, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    train = extract(load_images(train_rows), model, 32)
    valid = extract(val_images, model, 32)
    cpu = LockedModels(study, torch.device("cpu"))
    selected = {row["path"] for row in sample_rows(val_rows, 10, plan["fusion_seed"])}
    indexes = [i for i, row in enumerate(val_rows) if row["path"] in selected]
    samples = [val_images[i] for i in indexes]
    report = {}
    for encoder, key in (("compact", "CNN-COMPACT-SVM"), ("resnet18", "CNN-RESNET-SVM")):
        reference = joblib.load(STUDY / study["selected"][key]["model"])
        p = reference.named_steps["linearsvc"].get_params()
        # Bình phương chuẩn của embedding sau scale là số chiều có phương sai trên Train.
        active = float(np.count_nonzero(reference.named_steps["standardscaler"].var_))
        weight = math.sqrt(active * 0.5)
        existing = read_manifest(ROOT / "experiments/TEXTURE-ABLATION-VAL-V1" / f"{encoder}-embedding-patients.csv")
        expected = read_json(ROOT / "experiments/TEXTURE-ABLATION-VAL-V1/results.json")["encoders"][encoder]["variants"]["embedding"]["patient"]
        block_reports = {}
        with threadpool_limits(limits=4):
            embedding_scaler = reference.named_steps["standardscaler"]
            baseline = reference.named_steps["linearsvc"]
            baseline_timing = measure_cpu(lambda image: predict_cpu(cpu, image, encoder, baseline, embedding_scaler),
                                          samples, reference.predict(valid[encoder][indexes]))
            z_train, z_val = (embedding_scaler.transform(values[encoder]) for values in (train, valid))
            for method in ("hog_unit", "hog_pca", "hog_glcm_unit"):
                mode = "pca" if method == "hog_pca" else "unit"
                hog_train, hog_val, hog_transforms = normalized(train["hog"], valid["hog"], mode, plan["fusion_pca_components"], plan["fusion_seed"])
                blocks = [hog_transforms]
                wide = [z_train, weight * hog_train]
                narrow = [z_val, weight * hog_val]
                if method == "hog_glcm_unit":
                    a, b, glcm_transforms = normalized(train["glcm"], valid["glcm"], "unit", None, plan["fusion_seed"])
                    blocks.append(glcm_transforms)
                    wide.append(weight * a)
                    narrow.append(weight * b)
                estimator = type(reference.named_steps["linearsvc"])(**p)
                estimator.fit(np.column_stack(wide), targets(train_rows))
                output = estimator.predict(np.column_stack(narrow))
                name = f"{encoder}-{method}"
                persist_predictions(out, name, val_rows, output)
                patients = read_manifest(out / f"{name}-patients.csv")
                score = patient_metrics(targets(patients, "truth"), targets(patients, "prediction"))
                classifier_path = out / f"{name}-svm.joblib"
                joblib.dump({"classifier": estimator, "embedding_scaler": embedding_scaler, "blocks": blocks,
                             "weight": weight}, classifier_path)
                timing = measure_cpu(lambda image: predict_cpu(cpu, image, encoder, estimator, embedding_scaler, weight, blocks),
                                     samples, output[indexes])
                block_reports[method] = {"patient": score,
                                         "delta_embedding_pp": 100 * (score["macro_f1"] - expected["macro_f1"]),
                                         "paired": compare_cases(patients, existing, "truth"), "pipeline_bytes": classifier_path.stat().st_size,
                                         "cpu_ms": timing,
                                         "features": int(estimator.n_features_in_)}
                print(encoder, method, f"{score['macro_f1']:.4%}", flush=True)
        report[encoder] = {"results": block_reports, "baseline_macro_f1": expected["macro_f1"],
                           "baseline_svm_bytes": (STUDY / study["selected"][key]["model"]).stat().st_size,
                           "baseline_cpu_ms": baseline_timing}
    after = protected_files()
    if after != before:
        raise ValueError("Kết quả Test cũ khác khóa.")
    timings = read_json(BENCHMARK / "cpu_validation.json")["timings_ms"]
    write_json(out / "results.json", {"checkpoint_lock_sha256": sha256(lock), "plan_sha256": sha256(PLAN), "encoders": report,
                                      "validation_similarity": similarity(val_rows, valid), "timing_cpu_threads": 4,
                                      "script_sha256": sha256(__file__), "locked_cpu_p50_ms": {
                                          name: item["p50"] for name, item in timings.items()}, "tests_after": after})


if __name__ == "__main__":
    main()
