"""Tải các volume T1w và mask glioma của Gazi Brains 2020 v2."""

import argparse
import shutil
import struct
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from src.common import ROOT, sha256, write_csv


GAZI = ROOT / "data" / "raw" / "gazi-brains-v2"
DATASET_URL = "https://www.kaggle.com/datasets/gazibrains2020/gazi-brains-2020/versions/2"
DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download/gazibrains2020/gazi-brains-2020/"
MAX_ARCHIVE = 96 * 1024 * 1024


def files_for_case(case):
    subject = f"sub-{case:02d}"
    for sequence in ("t1w", "dseg") if case <= 50 else ("t1w",):
        yield case, subject, sequence, f"data/{case:03d}/{subject}_{sequence}.nii"


def verify_archive(path, source_file):
    expected = PurePosixPath(source_file).name
    with zipfile.ZipFile(path) as archive:
        member, = [entry for entry in archive.infolist() if not entry.is_dir()]
        if PurePosixPath(member.filename).name != expected or member.file_size > MAX_ARCHIVE:
            raise ValueError(f"Thành phần ZIP khác dự kiến: {member.filename}")
        with archive.open(member) as file:
            header = file.read(352)
        if len(header) != 352 or header[344:348] != b"n+1\0":
            raise ValueError(f"Header NIfTI sai: {member.filename}")
        endian = "<" if struct.unpack_from("<i", header)[0] == 348 else ">"
        dimensions = struct.unpack_from(endian + "8h", header, 40)
        if struct.unpack_from(endian + "i", header)[0] != 348 or dimensions[0] != 3 or min(dimensions[1:4]) < 1:
            raise ValueError(f"Volume NIfTI ba chiều không hợp lệ: {member.filename}")
        if archive.testzip() is not None:
            raise ValueError(f"CRC ZIP không khớp: {path.name}")
    return member.filename, "x".join(map(str, dimensions[1:4]))


def download_file(job, destination):
    case, subject, sequence, source_file = job
    folder = destination / "archives" / subject
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / f"{sequence}.zip"
    partial = archive.with_suffix(".part")
    # Dùng lại hai ZIP T1w đã tải và xác minh ở mốc khảo sát.
    pilot = ROOT / "data" / "processed" / "external_candidates" / "gazi_brains_v2_pilot" / f"{subject}_t1w.zip"
    reused = archive.exists()
    if not reused and sequence == "t1w" and pilot.is_file():
        shutil.copyfile(pilot, partial)
        verify_archive(partial, source_file)
        partial.replace(archive)
        reused = True
    if not archive.exists():
        url = DOWNLOAD + urllib.parse.quote(source_file, safe="") + "?datasetVersionNumber=2"
        request = urllib.request.Request(url, headers={
            "User-Agent": "MRI dataset metadata verification", "Range": "bytes=0-",
        })
        for attempt in range(1, 5):
            try:
                with urllib.request.urlopen(request, timeout=30) as response, partial.open("wb") as file:
                    count = 0
                    while chunk := response.read(1024 * 1024):
                        count += len(chunk)
                        if count > MAX_ARCHIVE:
                            raise ValueError("Phản hồi vượt giới hạn của một volume Gazi.")
                        file.write(chunk)
                verify_archive(partial, source_file)
                partial.replace(archive)
                break
            except (OSError, ValueError, zipfile.BadZipFile) as error:
                print(f"{subject} {sequence} | lần {attempt} | {type(error).__name__}: {error}", flush=True)
                if attempt == 4:
                    raise
                time.sleep(attempt)
    member, dimensions = verify_archive(archive, source_file)
    print(f"{subject} {sequence} | {'dùng lại' if reused else 'tải xong'} | {dimensions} | {archive.stat().st_size} byte",
          flush=True)
    return {
        "case": case, "subject": subject, "label": "glioma" if case <= 50 else "notumor", "sequence": sequence,
        "remote_path": source_file, "archive": archive.relative_to(destination).as_posix(), "member": member,
        "shape": dimensions, "bytes": archive.stat().st_size, "sha256": sha256(archive),
    }


def download(destination, workers):
    jobs = [job for case in range(1, 101) for job in files_for_case(case)]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(lambda job: download_file(job, destination), jobs))
    write_csv(destination / "volumes.csv", tuple(rows[0]), rows)
    print(f"Đã xác thực {len(rows)} ZIP của 100 ca Gazi Brains v2.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=GAZI)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    download(args.destination, args.workers)
