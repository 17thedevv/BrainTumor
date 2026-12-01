import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from src.common import DATA, METRICS, sha256, write_json

SOURCE = "https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/1"
DOI = "https://doi.org/10.34740/kaggle/dsv/2645886"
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
        if not zipfile.is_zipfile(part):
            raise ValueError("Kaggle không trả về tệp ZIP hợp lệ.")
        part.replace(archive)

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
        "archive_sha256": sha256(archive),
        "archive_entries": len(members),
    })
    print(f"Extracted {len(members)} files to {DATA}")


if __name__ == "__main__":
    main()
