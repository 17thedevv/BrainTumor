"""Khóa cohort OpenNeuro và đối chiếu hai ngưỡng lấy lát trên Test ngoài nguồn V2."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import requests
import torch

from scripts.download_external_mri import PLAN as PREVIOUS_PLAN, download
from scripts.evaluate_external_mri import class_f1, paired_macro_f1
from scripts.patient_benchmark import persist_predictions, summarize, verified_lock, verify_images
from scripts.prepare_external_mri import MANIFEST as PREVIOUS_MANIFEST
from scripts.prepare_external_mri import cross_cohort_collisions, export_rows, nifti_volume, physical_frame
from scripts.prepare_patient_benchmark import scan
from scripts.validate_mri_preprocessing import OUTPUT as VALIDATION, PLAN as VALIDATION_PLAN
from scripts.validate_mri_preprocessing import LockedModels, intensity_limits, sealed_results, slice_indices, window_pixels
from src.common import CLASSES, DATA, MANIFEST as ORIGINAL_MANIFEST, ROOT, read_json, read_manifest, sha256, write_csv, write_json

PLAN = ROOT / "configs/external_mri_v2.json"
RAW = ROOT / "data/raw/external_mri_v2"
OUTPUT = ROOT / "experiments/EXTERNAL-MRI-V2"
LOCK = OUTPUT / "input_lock.json"
TEST = OUTPUT / "test"
MANIFEST = ROOT / "data/manifests/external_mri_v2.csv"
IMAGES = ROOT / "data/processed/external_mri_v2/axial"
COHORT = "cohort.json"
GITHUB = "https://raw.githubusercontent.com/OpenNeuroDatasets"
MIRROR = "https://s3.amazonaws.com/openneuro.org"
GLIOMA_HISTOLOGY = (
    "oligo-astrocytoma", "ependymoma", "anaplastic astrocytoma", "oligodendroglioma", "glioma", "astrocytoma",
)


def patient_label(source, row):
    if source == "ds006248" and row["hormonal_activity"] == "NFPA":
        return "pituitary"
    if source == "ds001226":
        pathology = row["tumor type & grade"].lower()
        if pathology == "none" and row["participant_id"].startswith("sub-CON"):
            return "notumor"
        if pathology.startswith("meningioma "):
            return "meningioma"
        if any(pathology.startswith(f"{kind} ") for kind in GLIOMA_HISTOLOGY):
            return "glioma"
    raise ValueError(f"Nhãn chưa khai báo cho {source}/{row['participant_id']}.")


def inventory(source, config):
    prefix = f"{GITHUB}/{source}/{config['version']}"
    directory = RAW / source
    participants = directory / "participants.tsv"
    description = directory / "dataset_description.json"
    download(f"{prefix}/participants.tsv", participants)
    download(f"{prefix}/dataset_description.json", description)
    doi = read_json(description)["DatasetDOI"].lower().removeprefix("doi:")
    if doi != f"10.18112/openneuro.{source}.v{config['version']}":
        raise ValueError(f"DOI snapshot không khớp cho {source}.")

    response = requests.get(f"https://api.github.com/repos/OpenNeuroDatasets/{source}/git/trees/{config['version']}",
                            params={"recursive": "1"}, timeout=25)
    response.raise_for_status()
    tree = response.json()
    if tree["truncated"] or tree["sha"] != config["tree"]:
        raise ValueError(f"Chỉ mục snapshot không khớp cho {source}.")
    paths = {entry["path"]: entry["sha"] for entry in tree["tree"] if entry["type"] == "blob"}
    for metadata in (participants, description):
        if git_blob_sha(metadata.read_bytes()) != paths[metadata.name]:
            raise ValueError(f"Metadata không khớp snapshot: {source}/{metadata.name}")

    cases = []
    with participants.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            subject = row["participant_id"]
            label = patient_label(source, row)
            key = config["sequence"].format(subject=subject)
            if not re.fullmatch(r"sub-[a-zA-Z0-9]+", subject) or label not in config["labels"]:
                raise ValueError(f"Mã ca hoặc nhãn không hợp lệ: {source}/{subject}")
            if key in paths:
                cases.append({"patient_id": f"{source}-{subject}", "bids_subject": subject, "source": source,
                              "label": label, "reference": key, "pointer_blob_sha1": paths[key]})
            else:
                print(f"Thiếu chuỗi MRI theo kế hoạch: {source}/{subject}", flush=True)
    if len({case["patient_id"] for case in cases}) != len(cases):
        raise ValueError(f"Mã ca lặp trong {source}.")
    return cases


def git_blob_sha(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def volume_path(case):
    return RAW / case["source"] / case["reference"]


def acquire_case(case, config):
    source = case["source"]
    key = case["reference"]
    pointer = requests.get(f"{GITHUB}/{source}/{config['version']}/{key}", timeout=25)
    pointer.raise_for_status()
    if git_blob_sha(pointer.content) != case["pointer_blob_sha1"]:
        raise ValueError(f"Con trỏ Git Annex không khớp snapshot: {source}/{key}")
    match = re.fullmatch(r"(MD5|SHA256)E?-s(\d+)--([a-f0-9]+)(?:\.nii\.gz)?",
                         PurePosixPath(pointer.text.strip()).name)
    if not match:
        raise ValueError(f"Con trỏ Git Annex không xác định được mã băm: {source}/{key}")
    algorithm, size, expected = match.groups()
    path = volume_path(case)
    download(f"{MIRROR}/{source}/{key}", path)
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, algorithm.lower()).hexdigest()
    if path.stat().st_size != int(size) or actual != expected:
        raise ValueError(f"NIfTI khác snapshot: {source}/{key}")
    print(f"Đã xác minh {case['patient_id']} | {case['label']} | {size} byte", flush=True)
    return case | {"bytes": int(size), "annex_digest": f"{algorithm.lower()}:{expected}", "volume_sha256": sha256(path)}


def acquire(plan):
    if LOCK.exists():
        raise ValueError("Đầu vào Test V2 đã khóa.")
    by_label = defaultdict(list)
    for source, config in plan["sources"].items():
        for case in inventory(source, config):
            by_label[case["label"]].append(case)

    def rank(case):
        key = f"{plan['sampling_seed']}:{case['source']}:{case['bids_subject']}"
        return hashlib.sha256(key.encode()).hexdigest()

    eligible = Counter({label: len(by_label[label]) for label in CLASSES})
    support = plan["patients_per_label"]
    if any(count < support for count in eligible.values()):
        raise ValueError(f"Không đủ ca cho kế hoạch. Có {dict(eligible)}.")
    selected = [case for label in CLASSES for case in sorted(by_label[label], key=rank)[:support]]
    print(f"Ca có chuỗi MRI theo nhãn {dict(eligible)} | chọn {len(selected)} ca", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        cases = list(pool.map(lambda case: acquire_case(case, plan["sources"][case["source"]]), selected))
    write_json(RAW / COHORT, {"plan_sha256": sha256(PLAN), "eligible_by_label": eligible, "cases": cases})


def protocol(plan):
    validation, prior = read_json(VALIDATION_PLAN), read_json(PREVIOUS_PLAN)
    selection = read_json(VALIDATION / "results.json")
    before = sealed_results()
    if before != selection["sealed_after"]:
        raise ValueError("Khóa hoặc kết quả Test cũ khác bằng chứng trước đó.")
    if (sha256(VALIDATION_PLAN) != plan["validation_plan_sha256"] or validation["split"] != "validation"
            or selection["winner"] != plan["primary"] or plan["models"] != validation["models"]):
        raise ValueError("Cấu hình ứng viên hoặc mô hình khác lượt Validation.")
    variants = {variant["id"]: variant for variant in validation["variants"]}
    primary, comparator = variants[plan["primary"]], variants[plan["comparator"]]
    for variant, slices in ((primary, "tight"), (comparator, "wide")):
        if (variant["gazi_slices"], variant["window"], variant["crop"], variant["vote"]) != (slices, "volume", False, "all"):
            raise ValueError("Tiền xử lý hoặc luật bỏ phiếu khác cấu hình đã khóa.")
    return {
        "thresholds": {primary["id"]: validation["tight_foreground_min_fraction_of_peak"],
                       comparator["id"]: prior["foreground_min_fraction_of_peak"]},
        "foreground_cutoff": prior["foreground_min_normalized_intensity"],
        "max_slices_per_case": prior["slices_per_patient"],
    }, before


def prepare_case(case, settings):
    path = volume_path(case)
    if sha256(path) != case["volume_sha256"]:
        raise ValueError(f"NIfTI khác tệp đã xác minh: {path.name}")
    volume, spacing = nifti_volume(path)
    limits = intensity_limits(volume, sample=True)
    indexes = {name: slice_indices(volume, limits, fraction, settings["max_slices_per_case"],
                                   settings["foreground_cutoff"]).tolist()
               for name, fraction in settings["thresholds"].items()}
    directory = IMAGES / case["patient_id"]
    directory.mkdir(parents=True, exist_ok=True)
    images = {}
    for z in sorted(set().union(*indexes.values())):
        pixels = window_pixels(volume[:, :, z], limits)
        image = physical_frame(Image.fromarray(np.flipud(pixels.T)), spacing)
        name = directory / f"axial-{z:03d}.png"
        image.save(name)
        images[z] = scan((case["patient_id"], case["label"], case["source"], name))
    print(f"Đã trích lát {case['patient_id']} | {volume.shape} | {list(map(len, indexes.values()))}", flush=True)
    geometry = {"shape_ras": list(volume.shape), "spacing_xy_mm": list(map(float, spacing)), "indices": indexes}
    return images, geometry


def check_manifest(plan, rows, cases, settings):
    patients = {case["patient_id"]: case for case in cases}
    expected = {(pid, rule, index) for pid, case in patients.items()
                for rule in settings["thresholds"] for index in case["indices"][rule]}
    observed = set()
    for row in rows:
        pid = row["patient_id"]
        case = patients[pid]
        index = int(row["slice_index"])
        image = IMAGES / pid / f"axial-{index:03d}.png"
        if (row["group_id"] != pid or row["source"] != case["source"] or row["label"] != case["label"]
                or int(row["label_id"]) != CLASSES.index(case["label"]) or row["split"] != "test"
                or (DATA / row["path"]).resolve() != image.resolve()):
            raise ValueError(f"Dòng manifest không khớp mã ca, nhãn hoặc ảnh: {pid}.")
        observed.add((pid, row["preprocessing"], index))
    if (expected != observed or len(rows) != len(observed) or len(patients) != len(cases)
            or Counter(case["label"] for case in cases) != dict.fromkeys(CLASSES, plan["patients_per_label"])
            or any(not 1 <= len(indices) <= settings["max_slices_per_case"]
                   for case in cases for indices in case["indices"].values())):
        raise ValueError("Manifest không đủ ca ghép cặp, sai số lát hoặc lặp lát trong cùng cấu hình.")


def prepare(plan):
    if LOCK.exists():
        raise ValueError("Đầu vào Test V2 đã khóa.")
    settings, before = protocol(plan)
    study_path, study, development = verified_lock()
    acquisition = read_json(RAW / COHORT)
    if acquisition["plan_sha256"] != sha256(PLAN) or not set(plan["models"]) <= study["selected"].keys():
        raise ValueError("Danh sách ảnh nguồn hoặc checkpoint khác kế hoạch.")

    cases, images, rows = [], [], []
    for case in acquisition["cases"]:
        case_images, geometry = prepare_case(case, settings)
        cases.append(case | geometry)
        images.extend(case_images.values())
        for rule, indices in geometry["indices"].items():
            exported = export_rows(case_images[z] for z in indices)
            rows.extend(row | {"preprocessing": rule, "slice_index": z} for row, z in zip(exported, indices, strict=True))
    check_manifest(plan, rows, cases, settings)

    known = {}
    for old_rows, cohort in ((read_manifest(ORIGINAL_MANIFEST), "MRI-V1"),
                             (development, "PATIENT-BENCHMARK-V1"),
                             (read_manifest(PREVIOUS_MANIFEST), "EXTERNAL-MRI-V1")):
        for row in old_rows:
            path = (DATA / row["path"]).resolve()
            known[path] = (f"{cohort}-{row['group_id']}", row["label"], cohort, path)
    with ThreadPoolExecutor(max_workers=4) as executor:
        previous = list(executor.map(scan, known.values()))
    blocked, pairs = cross_cohort_collisions(previous, images)
    write_json(OUTPUT / "overlap_audit.json", {"previous_images": len(previous), "candidate_images": len(images),
                                             "blocked": sorted(blocked), "pairs": pairs})
    if blocked:
        raise ValueError(f"Phát hiện ca trùng hoặc gần trùng: {sorted(blocked)}.")
    if before != sealed_results():
        raise ValueError("Bằng chứng Test cũ đã thay đổi trong lúc chuẩn bị.")
    write_csv(MANIFEST, rows[0].keys(), rows)
    write_json(LOCK, {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "plan_sha256": sha256(PLAN),
        "script_sha256": sha256(__file__), "manifest_sha256": sha256(MANIFEST),
        "study_lock_sha256": sha256(study_path), "validation_results_sha256": sha256(VALIDATION / "results.json"),
        "acquisition_sha256": sha256(RAW / COHORT), "overlap_audit_sha256": sha256(OUTPUT / "overlap_audit.json"),
        "settings": settings, "models": plan["models"], "cases": cases, "old_test_sha256": before,
    })
    print(f"Đã khóa {len(cases)} ca | {len(images)} lát riêng | {len(rows)} dòng chung | SHA-256 {sha256(LOCK)}", flush=True)


def verify_inputs(plan):
    lock = read_json(LOCK)
    settings, old_test = protocol(plan)
    study_path, study, _ = verified_lock()
    files = {"plan": PLAN, "script": __file__, "manifest": MANIFEST, "study_lock": study_path,
             "validation_results": VALIDATION / "results.json", "acquisition": RAW / COHORT,
             "overlap_audit": OUTPUT / "overlap_audit.json"}
    for name, path in files.items():
        if lock[f"{name}_sha256"] != sha256(path):
            raise ValueError(f"Tệp khác khóa Test V2: {path}")
    if lock["settings"] != settings or lock["old_test_sha256"] != old_test or lock["models"] != plan["models"]:
        raise ValueError("Giao thức Test V2 hoặc kết quả Test cũ khác khóa.")
    rows = read_manifest(MANIFEST)
    check_manifest(plan, rows, lock["cases"], settings)
    verify_images(rows)
    for case in lock["cases"]:
        if sha256(volume_path(case)) != case["volume_sha256"]:
            raise ValueError(f"NIfTI khác khóa: {case['patient_id']}")
    return study, rows, old_test


def comparison(plan, stats, cases):
    primary, comparator = plan["primary"], plan["comparator"]
    paired, breakdown = {}, []
    for model in plan["models"]:
        first, second = cases[primary][model], cases[comparator][model]
        first_ids = [(row["patient_id"], row["truth"]) for row in first]
        second_ids = [(row["patient_id"], row["truth"]) for row in second]
        if first_ids != second_ids:
            raise ValueError(f"Hai quy tắc không đánh giá cùng ca: {model}.")
        truth = np.array([CLASSES.index(row["truth"]) for row in first])
        a = np.array([CLASSES.index(row["prediction"]) for row in first])
        b = np.array([CLASSES.index(row["prediction"]) for row in second])
        high, low = stats[primary][model]["patient"], stats[comparator][model]["patient"]
        paired[model] = paired_macro_f1(truth, a, b) | {
            f"{key}_delta_points": 100 * (high[key] - low[key]) for key in ("accuracy", "macro_f1")
        }
        for rule, predicted in ((primary, a), (comparator, b)):
            scores = class_f1(truth, predicted)
            for index, label in enumerate(CLASSES):
                actual = truth == index
                support = int(actual.sum())
                correct = int((actual & (predicted == index)).sum())
                breakdown.append({"preprocessing": rule, "model": model, "label": label, "patients": support,
                                  "correct": correct, "recall": correct / support, "f1": float(scores[index])})
    return paired, breakdown


def evaluate(plan):
    if TEST.exists():
        raise ValueError("Kết quả Test V2 đã được ghi.")
    study, rows, old_test = verify_inputs(plan)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = LockedModels(study, device)
    print(f"Bắt đầu Test V2 | {device} | khóa {sha256(LOCK)}", flush=True)

    paths = list(dict.fromkeys(row["path"] for row in rows))
    predictions = {model: {} for model in plan["models"]}
    for start in range(0, len(paths), 96):
        chunk = paths[start:start + 96]
        images = []
        for path in chunk:
            with Image.open(DATA / path) as original:
                images.append(original.convert("L"))
        for model, scores in models.scores(images).items():
            predictions[model].update(zip(chunk, scores.argmax(axis=1), strict=True))

    with TemporaryDirectory(prefix="test-", dir=OUTPUT) as directory:
        stage = Path(directory)
        stats, cases = {}, {}
        for rule in (plan["primary"], plan["comparator"]):
            subset = [row for row in rows if row["preprocessing"] == rule]
            (stage / rule).mkdir()
            stats[rule], cases[rule] = {}, {}
            for model in plan["models"]:
                guessed = [predictions[model][row["path"]] for row in subset]
                stats[rule][model] = persist_predictions(stage / rule, model, subset, guessed)
                cases[rule][model] = read_manifest(stage / rule / f"{model}-patients.csv")
                metrics = stats[rule][model]["patient"]
                print(f"{rule} | {model} | {len(subset)} lát | Accuracy {metrics['accuracy']:.4%} | "
                      f"Macro F1 {metrics['macro_f1']:.4%}", flush=True)
        paired, breakdown = comparison(plan, stats, cases)
        write_csv(stage / "patient_by_class.csv", breakdown[0].keys(), breakdown)
        after = sealed_results()
        if after != old_test:
            raise ValueError("Test cũ đã thay đổi trong lúc suy luận V2.")
        write_json(stage / "summary.json", {"lock_sha256": sha256(LOCK), "device": str(device), "results": stats,
                                            "paired_55_minus_25": paired, "old_test_sha256_after": after})
        stage.rename(TEST)


def verify_outputs(plan):
    _, rows, old_test = verify_inputs(plan)
    summary = read_json(TEST / "summary.json")
    if summary["lock_sha256"] != sha256(LOCK) or summary["old_test_sha256_after"] != old_test:
        raise ValueError("Khóa đầu vào hoặc kết quả Test cũ khác khóa khi suy luận.")
    cases = {}
    for rule in (plan["primary"], plan["comparator"]):
        subset = [row for row in rows if row["preprocessing"] == rule]
        cases[rule] = {}
        for model in plan["models"]:
            guesses = read_manifest(TEST / rule / f"{model}-images.csv")
            for row, guess in zip(subset, guesses, strict=True):
                if any(row[key] != guess[key] for key in ("path", "patient_id", "source", "label")):
                    raise ValueError(f"CSV dự đoán khác manifest: {rule}/{model}.")
            stats, expected = summarize(subset, [CLASSES.index(row["prediction"]) for row in guesses])
            saved = read_manifest(TEST / rule / f"{model}-patients.csv")
            if ([{key: str(value) for key, value in case.items()} for case in expected] != saved
                    or any(summary["results"][rule][model][key] != stats[key] for key in ("image", "patient"))):
                raise ValueError(f"CSV cấp ca hoặc số liệu không khớp: {rule}/{model}.")
            cases[rule][model] = saved
            print(f"Đã đối chiếu {rule}/{model} | {len(guesses)} dự đoán lát | {len(saved)} ca", flush=True)
    paired, breakdown = comparison(plan, summary["results"], cases)
    if (paired != summary["paired_55_minus_25"] or read_manifest(TEST / "patient_by_class.csv") !=
            [{key: str(value) for key, value in row.items()} for row in breakdown]):
        raise ValueError("Chênh lệch ghép cặp hoặc bảng theo nhãn không khớp.")
    print(f"Test cũ khớp {len(old_test)} SHA-256 | Test V2 {sha256(TEST / 'summary.json')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = {"acquire": acquire, "prepare": prepare, "test": evaluate, "verify": verify_outputs}
    parser.add_argument("phase", choices=phases)
    args = parser.parse_args()
    plan = read_json(PLAN)
    if tuple(plan["labels"]) != CLASSES:
        raise ValueError("Thứ tự nhãn khác cấu hình dự án.")
    phases[args.phase](plan)


if __name__ == "__main__":
    main()
