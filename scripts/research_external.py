"""Thu thập, khóa và đánh giá pilot MRI từ bốn nguồn độc lập, không đổi Test cũ."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import PurePosixPath
import re
import shutil
from time import sleep
from zipfile import BadZipFile
import zlib

import numpy as np
from PIL import Image
from remotezip import RemoteIOError, RemoteZip
import requests
import torch

from scripts.download_external_mri import download
from scripts.external_mri_v2 import GITHUB, MIRROR, MANIFEST as EXTERNAL_V2, git_blob_sha
from scripts.patient_benchmark import persist_predictions, verified_lock, verify_images
from scripts.prepare_external_mri import MANIFEST as EXTERNAL_V1, cross_cohort_collisions, export_rows, nifti_volume, physical_frame
from scripts.prepare_patient_benchmark import scan
from scripts.research_generalization import OUTPUT, patient_metrics, protected_files, targets
from scripts.validate_mri_preprocessing import LockedModels, intensity_limits, slice_indices, window_pixels
from src.common import CLASSES, DATA, MANIFEST, ROOT, read_json, read_manifest, sha256, write_csv, write_json


PLAN = ROOT / "configs/research_external_v3.json"
RAW = ROOT / "data/raw/research_external_v3"
IMAGES = ROOT / "data/processed/research_external_v3"
OUT = OUTPUT / "external-v3"
LOCK = OUT / "lock.json"
FIGSHARE = "https://api.figshare.com/v2"


def fetch(url):
    response = requests.get(url, timeout=(15, 60))
    response.raise_for_status()
    return response


def enumerate_openneuro(source, label):
    identifier, version = source["id"], source["version"]
    base = f"{GITHUB}/{identifier}/{version}"
    metadata = fetch(f"{base}/dataset_description.json").json()
    if (metadata["License"] != source["license"]
            or metadata["DatasetDOI"].lower().removeprefix("doi:") != f"10.18112/openneuro.{identifier}.v{version}"):
        raise ValueError("Giấy phép hoặc phiên bản OpenNeuro khác kế hoạch.")
    tree = fetch(f"https://api.github.com/repos/OpenNeuroDatasets/{identifier}/git/trees/{version}?recursive=1").json()
    if tree["truncated"] or tree["sha"] != source["tree"]:
        raise ValueError("Chỉ mục OpenNeuro khác snapshot đã định.")
    files = {entry["path"]: entry["sha"] for entry in tree["tree"] if entry["type"] == "blob"}
    subjects = fetch(f"{base}/participants.tsv")
    if git_blob_sha(subjects.content) != files["participants.tsv"]:
        raise ValueError("Bảng mã ca không khớp snapshot.")
    people = {line.split("\t")[0] for line in subjects.text.splitlines()[1:]}
    rows = []
    for path, checksum in files.items():
        parts = PurePosixPath(path).parts
        if parts[0] not in people or "anat" not in parts or not path.endswith(f"_{source['series']}.nii.gz"):
            continue
        subject = parts[0]
        if label == "meningioma" and not re.fullmatch(r"sub-olf\d+", subject):
            continue
        rows.append({"source": identifier, "subject": subject, "patient_id": f"{identifier}-{subject}", "label": label,
                     "member": path, "pointer": checksum})
    return rows


def enumerate_figshare(source):
    info = fetch(f"{FIGSHARE}/articles/27894084").json()
    archive, = [file for file in info["files"] if file["id"] == source["file_id"]]
    if info["license"]["name"] != source["license"] or archive["size"] != source["bytes"]:
        raise ValueError("Phiên bản hoặc giấy phép Figshare khác kế hoạch.")
    url = f"{FIGSHARE}/file/download/{source['file_id']}"
    with RemoteZip(url, timeout=(20, 90)) as zip_file:
        rows = []
        for member in zip_file.infolist():
            match = re.fullmatch(r"(\d+)_T1\.nii\.gz", member.filename)
            if match:
                pid = match[1]
                rows.append({"source": source["id"], "subject": pid, "patient_id": f"pandit-{pid}", "label": "pituitary",
                             "member": member.filename, "bytes": member.file_size, "crc": member.CRC})
    return rows


def raw_path(record):
    return RAW / record["source"] / f"{record['patient_id']}.nii.gz"


def archive_crc(path):
    crc = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2 * 1024 * 1024), b""):
            crc = zlib.crc32(chunk, crc)
    return crc


def preserve_mismatch(path):
    saved = path.with_suffix(f".{sha256(path)[:16]}.mismatch")
    path.replace(saved)
    print("Lưu volume khác chỉ mục tại", saved, flush=True)


def retrieve(record, source):
    target = raw_path(record)
    target.parent.mkdir(parents=True, exist_ok=True)
    identifier = record["source"]
    member = record["member"]
    if "file_id" in source:
        if target.exists() and (target.stat().st_size, archive_crc(target)) != (record["bytes"], record["crc"]):
            preserve_mismatch(target)
        if not target.exists():
            url = f"{FIGSHARE}/file/download/{source['file_id']}"
            for attempt in range(3):
                try:
                    with RemoteZip(url, timeout=(25, 120)) as archive:
                        info = archive.getinfo(member)
                        if (info.file_size, info.CRC) != (record["bytes"], record["crc"]):
                            raise ValueError("Mục ZIP đã đổi metadata.")
                        temp = target.with_suffix(".partial")
                        with archive.open(info) as image, temp.open("wb") as out:
                            shutil.copyfileobj(image, out, 2 * 1024 * 1024)
                        if temp.stat().st_size != info.file_size:
                            raise OSError("Dữ liệu Figshare tải thiếu.")
                        temp.replace(target)
                    break
                except (OSError, RemoteIOError, BadZipFile, requests.RequestException) as error:
                    print(record["patient_id"], "lỗi", attempt + 1, error, flush=True)
                    if attempt == 2:
                        raise
                    sleep(attempt + 1)
    else:
        prefix = f"{GITHUB}/{identifier}/{source['version']}"
        pointer = fetch(f"{prefix}/{member}")
        if git_blob_sha(pointer.content) != record["pointer"]:
            raise ValueError("Con trỏ OpenNeuro khác snapshot.")
        algorithm, size, expected = re.fullmatch(r"(MD5|SHA256)E?-s(\d+)--([a-f0-9]+)(?:\.nii\.gz)?",
                                                  PurePosixPath(pointer.text.strip()).name).groups()
        if record["label"] == "meningioma":
            meta = fetch(f"{prefix}/{member.removesuffix('.nii.gz')}.json").json()
            series = " ".join(meta.get(key, "") for key in ("SeriesDescription", "ProtocolName")).lower()
            if not re.search(r"(?:_ce\b|\+c\b|post|contrast|\+g|gd)", series):
                print("Bỏ ca chưa xác minh CE-T1w", record["patient_id"], flush=True)
                return None
        def matches_pointer():
            with target.open("rb") as stream:
                return int(size) == target.stat().st_size and hashlib.file_digest(stream, algorithm.lower()).hexdigest() == expected

        if target.exists() and not matches_pointer():
            preserve_mismatch(target)
        try:
            download(f"{MIRROR}/{identifier}/{member}", target)
        except requests.HTTPError as error:
            if error.response is None or error.response.status_code != 404:
                raise
            print("Bỏ ca có con trỏ nhưng thiếu volume trên S3", record["patient_id"], flush=True)
            return None
        if not matches_pointer():
            raise ValueError(f"Volume khác con trỏ OpenNeuro: {identifier}/{member}")
    print("Đã tải", record["patient_id"], target.stat().st_size, flush=True)
    return record | {"sha256": sha256(target)}


def collect(plan, label):
    source = plan["sources"][label]
    rows = enumerate_figshare(source) if label == "pituitary" else enumerate_openneuro(source, label)
    ordered = sorted(rows, key=lambda r: hashlib.sha256(f"{plan['sampling_seed']}:{r['source']}:{r['subject']}".encode()).digest())
    if len({row["patient_id"] for row in ordered}) != len(ordered):
        raise ValueError(f"Mã ca lặp ở {label}.")
    print(label, "có", len(ordered), "mã ca trong chỉ mục", flush=True)
    selected = []
    support = plan["patients_per_label"]
    offset = 0
    with ThreadPoolExecutor(max_workers=4 if label == "pituitary" else 3) as pool:
        while len(selected) < support and offset < len(ordered):
            need = support - len(selected)
            candidates = ordered[offset:offset + need]
            selected.extend(item for item in pool.map(lambda row: retrieve(row, source), candidates) if item is not None)
            offset += len(candidates)
    if len(selected) == support:
        return len(rows), selected
    raise ValueError(f"Thiếu ca đạt tiêu chí cho {label}.")


def acquire(plan):
    if LOCK.exists():
        raise ValueError("Cohort đã khóa.")
    with ThreadPoolExecutor(max_workers=4) as pool:
        inventories = dict(zip(CLASSES, pool.map(lambda label: collect(plan, label), CLASSES), strict=True))
    write_json(OUT / "acquired.json", inventories)


def prepare(plan):
    if LOCK.exists():
        raise ValueError("Cohort đã khóa.")
    before = protected_files()
    study_lock, _, development_rows = verified_lock()
    acquired = read_json(OUT / "acquired.json")
    cases = [row for label in CLASSES for row in acquired[label][1]]
    if Counter(row["label"] for row in cases) != dict.fromkeys(CLASSES, plan["patients_per_label"]):
        raise ValueError("Cohort thiếu nhãn hoặc ca.")
    rows = []
    for case in cases:
        path = raw_path(case)
        if sha256(path) != case["sha256"]:
            raise ValueError(f"Volume đã đổi: {path.name}")
        volume, spacing = nifti_volume(path)
        bounds = intensity_limits(volume, sample=True)
        indices = slice_indices(volume, bounds, 0.55, 11, 0.08)
        cid = case["patient_id"]
        folder = IMAGES / cid
        folder.mkdir(parents=True, exist_ok=True)
        print(cid, volume.shape, len(indices), flush=True)
        for z in indices:
            pixels = window_pixels(volume[:, :, z], bounds)
            image = physical_frame(Image.fromarray(np.flipud(pixels.T)), spacing)
            file = folder / f"axial-{z:03d}.png"
            image.save(file)
            rows.append(scan((cid, case["label"], case["source"], file)))

    old = {row["path"]: (f"old-{row['group_id']}", row["label"], "reference", (DATA / row["path"]).resolve())
           for row in (*read_manifest(MANIFEST), *development_rows, *read_manifest(EXTERNAL_V1), *read_manifest(EXTERNAL_V2))}
    with ThreadPoolExecutor(max_workers=4) as pool:
        references = list(pool.map(scan, old.values()))
    blocked, pairs = cross_cohort_collisions(references, rows)
    write_json(OUT / "overlap.json", {"references": len(references), "blocked": sorted(blocked), "accepted_pairs": len(pairs)})
    if blocked:
        raise ValueError(f"Rà trùng phát hiện ca chưa độc lập: {sorted(blocked)}")
    records = export_rows(rows)
    path = OUT / "manifest.csv"
    write_csv(path, records[0].keys(), records)
    write_json(LOCK, {"plan_sha256": sha256(PLAN), "script_sha256": sha256(__file__), "manifest_sha256": sha256(path),
                     "study_lock_sha256": sha256(study_lock), "inputs": cases, "tests_before": before})


def evaluate(plan):
    lock = read_json(LOCK)
    study_path, study, _ = verified_lock()
    manifest = OUT / "manifest.csv"
    current = dict(plan=sha256(PLAN), script=sha256(__file__), manifest=sha256(manifest), study_lock=sha256(study_path))
    if any(lock[f"{key}_sha256"] != value for key, value in current.items()) or lock["tests_before"] != protected_files():
        raise ValueError("Checkpoint, manifest hoặc Test cũ khác khóa.")
    if any(sha256(raw_path(case)) != case["sha256"] for case in lock["inputs"]):
        raise ValueError("Volume nguồn khác khóa.")
    rows = read_manifest(manifest)
    verify_images(rows)
    destination = OUT / "evaluation"
    destination.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    model = LockedModels(study, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    images = []
    for row in rows:
        with Image.open(DATA / row["path"]) as image:
            images.append(image.convert("L"))
    scores = model.scores(images)
    report = {name: persist_predictions(destination, name, rows, scores[name].argmax(axis=1)) for name in plan["models"]}
    for name, result in report.items():
        cases = read_manifest(destination / f"{name}-patients.csv")
        result["patient"] = patient_metrics(targets(cases, "truth"), targets(cases, "prediction"))
    if lock["tests_before"] != protected_files():
        raise ValueError("Kết quả Test cũ đã thay đổi.")
    write_json(destination / "results.json", {"lock_sha256": sha256(LOCK), "models": report, "tests_after": lock["tests_before"]})
    print({name: report[name]["patient"]["macro_f1"] for name in report}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"acquire": acquire, "prepare": prepare, "evaluate": evaluate}
    parser.add_argument("step", choices=actions)
    actions[parser.parse_args().step](read_json(PLAN))
