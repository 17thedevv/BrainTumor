"""Lấy ảnh MRI từ các kho công khai theo kế hoạch Test ngoài nguồn."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from hashlib import sha256 as digest
import os
from pathlib import Path, PurePosixPath
import shutil
import time
from zipfile import BadZipFile, ZipFile
import zlib

from src.common import ROOT, read_json, sha256, write_json

PLAN = ROOT / "configs/external_mri_v1.json"
RAW = ROOT / "data/raw/external_mri_v1"


@dataclass(frozen=True)
class Case:
    patient_id: str
    label: str
    source: str
    reference: str
    path: Path


def download(url, target):
    import requests

    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(f"{target.suffix}.{os.getpid()}.partial")
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(20, 90)) as response:
                response.raise_for_status()
                if response.status_code != 200 or "text/html" in response.headers.get("Content-Type", ""):
                    raise OSError(f"Phản hồi khác tệp đầy đủ: {url}")
                with temp.open("wb") as out:
                    for chunk in response.iter_content(1024 * 1024):
                        out.write(chunk)
            temp.replace(target)
            return
        except (OSError, requests.RequestException) as error:
            print(f"Tải {target.name}, lần {attempt + 1}: {error}", flush=True)
            if attempt == 2:
                raise
            time.sleep(attempt + 2)


def paired_index(group, url, expected_size):
    from remotezip import RemoteZip

    inventory = RAW / f"{group}_index.json"
    if not inventory.exists():
        with RemoteZip(url, timeout=60) as archive:
            write_json(inventory, [{"path": item.filename, "size": item.file_size,
                                    "crc32": f"{item.CRC:08x}", "offset": item.header_offset}
                                   for item in archive.infolist()])
    rows = read_json(inventory)
    if max(item["offset"] for item in rows) >= expected_size:
        raise ValueError(f"Chỉ mục ZIP khác kích thước công bố: {group}")
    return {item["path"]: item for item in rows
            if (len(PurePosixPath(item["path"]).parts) == 3
                and item["path"].startswith(f"{group}/") and item["path"].endswith("/CE-T1W.nii.gz"))}


def ranked_cases(plan):
    sources = plan["sources"]
    tcga = RAW / "tcga_lgg.zip"
    download(sources["glioma"]["url"], tcga)
    if sha256(tcga) != sources["glioma"]["archive_sha256"]:
        raise ValueError("ZIP TCGA-LGG khác bản đã xác minh.")
    with ZipFile(tcga) as archive:
        glioma = sorted({PurePosixPath(name).parts[1] for name in archive.namelist()
                         if name.startswith("kaggle_3m/TCGA_") and name.endswith(".tif")})
    metadata = RAW / "ds000030_participants.tsv"
    download(f'{sources["notumor"]["url"]}/participants.tsv', metadata)
    with metadata.open(encoding="utf-8-sig", newline="") as source:
        controls = [row["participant_id"] for row in csv.DictReader(source, delimiter="\t")
                    if row["diagnosis"] == "CONTROL" and row["T1w"] == "1" and row["ghost_NoGhost"] == "No_ghost"]
    cases = defaultdict(list)
    for subject in glioma:
        patient_id = "-".join(subject.split("_")[:3])
        cases["glioma"].append(Case(patient_id, "glioma", sources["glioma"]["name"], subject, tcga))
    for subject in controls:
        key = f"{subject}/anat/{subject}_T1w.nii.gz"
        cases["notumor"].append(Case(f"ucla-{subject}", "notumor", sources["notumor"]["name"], key,
                                     RAW / "notumor" / f"{subject}.nii.gz"))
    for label, group in (("meningioma", "meningioma"), ("pituitary", "pituitary-tumor")):
        source = sources[label]
        for key in paired_index(group, source["url"], source["archive_bytes"]):
            subject = PurePosixPath(key).parts[1]
            cases[label].append(Case(f"paired-{group}-{subject}", label, source["name"], key,
                                     RAW / label / f"{subject}.nii.gz"))
    all_ids = [case.patient_id for group in cases.values() for case in group]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Nguồn có ca lặp. Cần chọn phiên chụp duy nhất theo mã bệnh nhân.")
    for label, group in cases.items():
        group.sort(key=lambda case: digest(f"{plan['selection_seed']}:{label}:{case.patient_id}".encode()).digest())
    return cases


def fetch_case(case, plan):
    import requests
    from remotezip import RemoteIOError, RemoteZip

    if case.label == "glioma":
        return case.path
    source = plan["sources"][case.label]
    if case.label == "notumor":
        download(f'{source["url"]}/{case.reference}', case.path)
    else:
        expected = paired_index(case.reference.split("/")[0], source["url"], source["archive_bytes"])[case.reference]
        if case.path.is_file() and case.path.stat().st_size == expected["size"]:
            crc = 0
            with case.path.open("rb") as stream:
                while data := stream.read(1024 * 1024):
                    crc = zlib.crc32(data, crc)
            if f"{crc:08x}" == expected["crc32"]:
                return case.path
        if case.path.exists():
            print(f"Tải lại {case.patient_id}: kích thước hoặc CRC của tệp cục bộ khác mục ZIP.", flush=True)
        case.path.parent.mkdir(parents=True, exist_ok=True)
        partial = case.path.with_suffix(f".{os.getpid()}.partial")
        for attempt in range(3):
            try:
                with RemoteZip(source["url"], timeout=(20, 120)) as archive:
                    member = archive.getinfo(case.reference)
                    if member.file_size != expected["size"] or f"{member.CRC:08x}" != expected["crc32"]:
                        raise ValueError(f"Mục ZIP thay đổi sau kiểm tra chỉ mục: {case.reference}")
                    with archive.open(member) as image, partial.open("wb") as out:
                        shutil.copyfileobj(image, out, length=1024 * 1024)
                if partial.stat().st_size != expected["size"]:
                    raise OSError(f"Tải thiếu: {case.reference}")
                partial.replace(case.path)
                break
            except (OSError, BadZipFile, RemoteIOError, requests.RequestException) as error:
                print(f"Tải {case.label}/{case.path.name}, lần {attempt + 1}: {error}", flush=True)
                if attempt == 2:
                    raise
                time.sleep(attempt + 2)
    print(f"{case.label} {case.patient_id} | {case.path.stat().st_size} byte", flush=True)
    return case.path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    plan = read_json(PLAN)
    cases = ranked_cases(plan)
    print(f"Số mã ca trong chỉ mục: { {label: len(rows) for label, rows in cases.items()} }", flush=True)
    order = [case for label in plan["labels"] if label != "glioma"
             for case in cases[label][:plan["patients_per_label"]]]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(lambda case: fetch_case(case, plan), order))


if __name__ == "__main__":
    main()
