import csv
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "mri-v1"
MANIFEST = ROOT / "data" / "manifests" / "split.csv"
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"
CLASSES = ("glioma", "meningioma", "notumor", "pituitary")
LABELS = ("U thần kinh đệm", "U màng não", "Không có khối u", "U tuyến yên")
SEED = 42


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, columns, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def read_manifest(path=MANIFEST, split=None):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return [row for row in csv.DictReader(file) if split is None or row["split"] == split]


def sample_rows(rows, limit_per_class, seed=SEED):
    rng = random.Random(seed)
    result = []
    for label in CLASSES:
        by_label = [item for item in rows if item["label"] == label]
        result.extend(rng.sample(by_label, min(limit_per_class, len(by_label))))
    return result
