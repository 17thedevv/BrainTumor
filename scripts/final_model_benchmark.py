"""Chốt mô hình theo Validation cấp ca và đối chiếu các Test đã khóa."""

from datetime import datetime, timezone
from functools import partial
import hashlib
import os

import numpy as np
from PIL import Image
import torch

from scripts.download_external_mri import PLAN as EXTERNAL_V1_PLAN
from scripts.evaluate_external_mri import paired_macro_f1
from scripts.external_mri_v2 import LOCK as EXTERNAL_V2_LOCK, MANIFEST as EXTERNAL_V2_MANIFEST
from scripts.external_mri_v2 import PLAN as EXTERNAL_V2_PLAN, TEST as EXTERNAL_V2_TEST
from scripts.patient_benchmark import OUTPUT as STUDY, predict_svm_payload, verified_lock, verify_images
from scripts.prepare_external_mri import LOCK as EXTERNAL_V1_LOCK
from scripts.review_mri_benchmark import IMAGES_PER_CLASS, SAMPLE_SEED, baseline_predict, benchmark
from scripts.validate_mri_preprocessing import OUTPUT as VALIDATION, PLAN as VALIDATION_PLAN
from scripts.validate_mri_preprocessing import LockedModels, case_predictions, gazi_validation, sealed_results, summarize_cases, views
from src.common import CLASSES, DATA, ROOT, read_json, read_manifest, sample_rows, sha256, write_csv, write_json
from src.inference import restore_model

PLAN = ROOT / "configs/final_model_benchmark_v1.json"
OUTPUT = ROOT / "experiments/FINAL-MODEL-BENCHMARK-V1"
EXPECTED_V2_SUMMARY = "c8e4b2b123d156a5e5267908b4bb1882eda08ce2d1e891aac33f8f7451b45e45"


def test_hashes():
    checksums = sealed_results()
    for path in (EXTERNAL_V2_PLAN, EXTERNAL_V2_LOCK, EXTERNAL_V2_MANIFEST, *sorted(EXTERNAL_V2_TEST.rglob("*"))):
        if path.is_file():
            checksums[path.relative_to(ROOT).as_posix()] = sha256(path)
    if checksums[(EXTERNAL_V2_TEST / "summary.json").relative_to(ROOT).as_posix()] != EXPECTED_V2_SUMMARY:
        raise ValueError("Kết quả Test ngoài nguồn V2 khác bản đã kiểm chứng.")
    return checksums


def compare_cases(first, second, truth_key):
    first_ids = [(row["patient_id"], row[truth_key]) for row in first]
    second_ids = [(row["patient_id"], row[truth_key]) for row in second]
    if first_ids != second_ids:
        raise ValueError("Các mô hình không dùng chung thứ tự mã ca và nhãn thật.")
    truth = np.array([CLASSES.index(row[truth_key]) for row in first])
    a, b = (np.array([CLASSES.index(row["prediction"]) for row in cases]) for cases in (first, second))
    return paired_macro_f1(truth, a, b)


def measure_cpu(study, rows, images, predictions):
    models = LockedModels(study, torch.device("cpu"))
    baseline, config, _ = restore_model(STUDY / study["selected"]["EXP-02"]["model"])
    predictors = {"EXP-02": partial(baseline_predict, model=baseline, size=config["size"])}
    for name, svm in models.pipelines.items():
        record = study["selected"][name]
        predictors[name] = partial(predict_svm_payload, svm=svm, size=models.compact_size, features=record["features"],
                                   include_texture=record["include_texture"], compact=models.compact,
                                   resnet=models.encoder, resnet_size=models.size)

    selected = {row["path"] for row in sample_rows(rows, IMAGES_PER_CLASS, SAMPLE_SEED)}
    samples = OUTPUT / "cpu_inputs"
    samples.mkdir()
    cpu_rows = []
    expected = {name: {} for name in predictors}
    for row, image in zip(rows, images, strict=True):
        key = row["path"]
        if key not in selected:
            cpu_rows.append(row)
            continue
        path = samples / (hashlib.sha256(key.encode()).hexdigest() + ".png")
        image.save(path)
        relative = os.path.relpath(path, DATA)
        cpu_rows.append({**row, "path": relative, "sha256": sha256(path)})
        for name in predictors:
            expected[name][relative] = predictions[name][key]
    return benchmark(cpu_rows, predictors, expected)


def locked_tests(models, preprocessing, winner):
    v1 = EXTERNAL_V1_LOCK.parent / "test"
    v2 = EXTERNAL_V2_TEST / preprocessing
    cohorts = (
        ("PATIENT-BENCHMARK-V1", STUDY / "test", read_json(STUDY / "test/summary.json")["test"]),
        ("EXTERNAL-MRI-V1", v1, read_json(v1 / "summary.json")["test"]),
        ("EXTERNAL-MRI-V2", v2, read_json(EXTERNAL_V2_TEST / "summary.json")["results"][preprocessing]),
    )
    output = {}
    for cohort, directory, scores in cohorts:
        cases = {name: read_manifest(directory / f"{name}-patients.csv") for name in models}
        output[cohort] = {
            "metrics": {name: scores[name]["patient"] for name in models},
            "paired_winner_minus_other": {name: compare_cases(cases[winner], cases[name], "truth")
                                          for name in models if name != winner},
        }
    return output


def main():
    plan = read_json(PLAN)
    validation_plan = read_json(VALIDATION_PLAN)
    saved = read_json(VALIDATION / "results.json")
    names = plan["models"]
    preprocessing = plan["preprocessing"]
    if (plan["selection_split"] != "validation" or preprocessing != saved["winner"]
            or names != validation_plan["models"] or sealed_results() != saved["sealed_after"]):
        raise ValueError("Kế hoạch, kết quả Validation hoặc Test cũ khác bản đã khóa.")
    config = next(variant for variant in validation_plan["variants"] if variant["id"] == preprocessing)
    lock_path, study, all_rows = verified_lock()
    rows = [row for row in all_rows if row["split"] == "validation"]
    verify_images(rows)
    before = test_hashes()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    write_json(OUTPUT / "run.json", {"started_at_utc": datetime.now(timezone.utc).isoformat(),
                                    "plan_sha256": sha256(PLAN), "script_sha256": sha256(__file__),
                                    "validation_plan_sha256": sha256(VALIDATION_PLAN),
                                    "checkpoint_lock_sha256": sha256(lock_path), "tests_before": before})

    originals = {}
    for row in rows:
        if row["source"] == "Figshare":
            with Image.open(DATA / row["path"]) as source:
                originals[row["path"]] = source.convert("L")
    gazi, _ = gazi_validation(rows, validation_plan, read_json(EXTERNAL_V1_PLAN))
    view_rows, images = views(rows, originals, {}, gazi, config, validation_plan)
    if {(row["patient_id"], row["label"]) for row in rows} != {(row["patient_id"], row["label"]) for row in view_rows}:
        raise ValueError("Danh sách mã ca hoặc nhãn Validation đã thay đổi.")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores = LockedModels(study, device).scores(images)

    stats, cases, predictions = {}, {}, {}
    columns = ("path", "patient_id", "source", "label", "split")
    write_csv(OUTPUT / "validation_manifest.csv", columns, ({key: row[key] for key in columns} for row in view_rows))
    for name in names:
        cases[name] = case_predictions(view_rows, scores[name], config["vote"])
        reference = read_manifest(VALIDATION / f"{preprocessing}-{name}-patients.csv")
        if [{key: str(value) for key, value in row.items()} for row in cases[name]] != reference:
            raise ValueError(f"Dự đoán cấp ca khác Validation đã lưu: {name}.")
        stats[name] = summarize_cases(cases[name])
        if stats[name] != saved["results"][preprocessing][name]:
            raise ValueError(f"Chỉ số khác Validation đã lưu: {name}.")
        guesses = [CLASSES[index] for index in scores[name].argmax(axis=1)]
        predictions[name] = dict(zip((row["path"] for row in view_rows), guesses, strict=True))
        write_csv(OUTPUT / f"{name}-images.csv", (*columns, "prediction"),
                  ({key: row[key] for key in columns} | {"prediction": guess}
                   for row, guess in zip(view_rows, guesses, strict=True)))
        write_csv(OUTPUT / f"{name}-patients.csv", cases[name][0].keys(), cases[name])
        print(f"{name} | {len(view_rows)} lát, {len(cases[name])} ca | Accuracy {stats[name]['accuracy']:.4%} | "
              f"Macro F1 {stats[name]['macro_f1']:.4%}", flush=True)

    ranking = sorted(names, key=lambda name: tuple(stats[name][metric] for metric in plan["validation_rank"]),
                     reverse=True)
    winner = ranking[0]
    write_json(OUTPUT / "selection.json", {"winner": winner, "ranking": ranking, "split": "validation",
                                          "preprocessing": preprocessing, "device": str(device), "metrics": stats,
                                          "validation_manifest_sha256": sha256(OUTPUT / "validation_manifest.csv"),
                                          "paired_winner_minus_other": {name: compare_cases(cases[winner], cases[name], "label")
                                                                        for name in ranking[1:]}})
    print(f"Đã ghi lựa chọn từ Validation: {winner}. Bắt đầu đo CPU trên các lát chung.", flush=True)
    timing = measure_cpu(study, view_rows, images, predictions)
    write_json(OUTPUT / "cpu_validation.json", timing)
    for name, measurement in timing["timings_ms"].items():
        print(f"{name} | CPU p50 {measurement['p50']:.2f} ms, p95 {measurement['p95']:.2f} ms", flush=True)

    tests = locked_tests(names, preprocessing, winner)
    after = test_hashes()
    if before != after:
        raise ValueError("Bằng chứng Test thay đổi trong lần đối chiếu.")
    write_json(OUTPUT / "summary.json", {"winner": winner, "selection_sha256": sha256(OUTPUT / "selection.json"),
                                        "locked_tests": tests, "tests_after": after})
    print(f"Đối chiếu Test đã lưu | {len(after)} SHA-256 trùng trước và sau.", flush=True)


if __name__ == "__main__":
    main()
