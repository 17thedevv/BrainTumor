import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from src.common import DATA, METRICS, sha256, write_json

SOURCE = "https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/1"
DOI = "https://doi.org/10.34740/kaggle/dsv/2645886"
ARCHIVE_SHA256 = "048b7413ce05bb52627046cfa5cde097b12e865aa80f6110959f547fd6fe4ef1"
DOWNLOAD = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "masoudnickparvar/brain-tumor-mri-dataset?datasetVersionNumber=1"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=DATA.parent / "brain-tumor-mri-v1.zip")
    args = parser.parse_args()
    archive = args.archive
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        part = archive.with_suffix(".part")
        urllib.request.urlretrieve(DOWNLOAD, part)
        if not zipfile.is_zipfile(part) or sha256(part) != ARCHIVE_SHA256:
            raise ValueError("Tệp tải xuống không khớp ZIP phiên bản 1.")
        part.replace(archive)
    if sha256(archive) != ARCHIVE_SHA256:
        raise ValueError("SHA-256 của tệp ZIP không khớp phiên bản 1.")

    with zipfile.ZipFile(archive) as source:
        members = [member for member in source.infolist() if not member.is_dir()]
        DATA.mkdir(parents=True, exist_ok=True)
        for member in members:
            relative = PurePosixPath(member.filename)
            destination = (DATA / relative).resolve()
            if not destination.is_relative_to(DATA.resolve()):
                raise ValueError(f"Đường dẫn bất thường trong ZIP: {member.filename}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as image, destination.open("wb") as target:
                shutil.copyfileobj(image, target)

    write_json(METRICS / "source.json", {
        "title": "Brain Tumor MRI Dataset",
        "author": "Masoud Nickparvar",
        "kaggle_version": 1,
        "dataset_url": SOURCE,
        "doi": DOI,
        "license_on_v1_card": "CC0 1.0",
        "archive_sha256": ARCHIVE_SHA256,
        "archive_entries": len(members),
    })
    print(f"Extracted {len(members)} files to {DATA}")


if __name__ == "__main__":
    main()
