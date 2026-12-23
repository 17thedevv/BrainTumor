from collections import Counter
import numpy as np
import pytest
import torch
from PIL import Image

from scripts.audit_patient_split import audit_patient_split
from scripts.patient_benchmark import patient_votes
from src.audit import duplicate_groups, make_splits, structural_similarity
from src.common import CLASSES, DATA, MANIFEST, read_manifest, sha256
from src.data import EpochSampler, MRIImages, frame, make_loader


def row(path, label="glioma", origin="Training", pixels=None, phash=0, thumbnail=None):
    return {"path": path, "label": label, "origin": origin, "pixels": pixels or path, "phash": phash,
            "sha256": path, "thumbnail": thumbnail}


def test_audit_uses_content_beyond_phash():
    a = np.tile(np.linspace(0, 1, 64, dtype=np.float32), (64, 1))
    b = a.T.copy()
    assert structural_similarity(a, a) == pytest.approx(1)
    assert structural_similarity(a, b) < 0.92
    groups, pairs, rejected = duplicate_groups([
        row("train", pixels="original", thumbnail=a),
        row("test", origin="Testing", pixels="original", thumbnail=a),
        row("collision", label="pituitary", thumbnail=b),
    ])
    assert sorted(map(len, groups)) == [1, 2]
    assert pairs[0]["pixel_exact"] and len(rejected) == 2
    manifest, excluded = make_splits(groups, 42)
    assert {row["path"]: row["split"] for row in manifest} == {"test": "test", "collision": "train"}
    assert excluded == [{"path": "train", "reason": "duplicate_group"}]


def test_split_deterministic_and_excludes_label_conflicts():
    groups = [[row(f"{label}-{index}", label)] for index in range(20) for label in CLASSES]
    groups.append([row("bad"), row("other", label="pituitary")])
    a, excluded = make_splits(groups, 42)
    b, _ = make_splits(list(reversed(groups)), 42)
    assert a == b
    assert sum(item["split"] == "validation" for item in a) == 12
    assert {item["path"] for item in excluded} == {"bad", "other"}


def test_patient_audit_requires_complete_ids_and_keeps_each_patient_in_one_split():
    rows = [
        {"split": "train", "patient_id": "case-01"},
        {"split": "train", "patient_id": "case-01"},
        {"split": "validation", "patient_id": "case-02"},
        {"split": "test", "patient_id": "case-03"},
    ]
    assert audit_patient_split(rows)["complete_and_disjoint_by_supplied_id"]
    rows[-1]["patient_id"] = " case-01 "
    overlap = audit_patient_split(rows)
    assert overlap["known_patients_in_multiple_splits"] == 1
    assert not overlap["complete_and_disjoint_by_supplied_id"]
    rows[-1]["patient_id"] = " "
    incomplete = audit_patient_split(rows)
    assert incomplete["images_missing_patient_id"]["test"] == 1
    assert incomplete["known_patients_in_multiple_splits"] == 0
    assert not incomplete["complete_and_disjoint_by_supplied_id"]


def test_patient_votes_uses_all_slices_and_rejects_conflicting_truth():
    rows = [
        {"patient_id": "case-01", "source": "Figshare", "label_id": 1},
        {"patient_id": "case-02", "source": "Gazi", "label_id": 2},
        {"patient_id": "case-01", "source": "Figshare", "label_id": 1},
    ]
    assert patient_votes(rows, [1, 2, 0]) == [
        {"patient_id": "case-01", "source": "Figshare", "truth": "meningioma", "prediction": "glioma", "images": 2},
        {"patient_id": "case-02", "source": "Gazi", "truth": "notumor", "prediction": "notumor", "images": 1},
    ]
    rows[-1]["label_id"] = 0
    with pytest.raises(ValueError, match="cùng một mã bệnh nhân"):
        patient_votes(rows, [1, 2, 0])


def test_pipeline_shape_and_deterministic_augmentation(tmp_path):
    for index in range(4):
        original = Image.new("L", (100, 50), 160)
        original.save(tmp_path / f"{index}.png")
    rows = [{"path": f"{index}.png", "label": name, "label_id": index} for index, name in enumerate(CLASSES)]
    dataset = MRIImages(rows, root=tmp_path, augment=True)
    image, label = dataset[(0, 2)]
    assert image.shape == (3, 224, 224) and label == 0
    assert torch.equal(image, dataset[(0, 2)][0])
    assert not torch.equal(image, dataset[(0, 3)][0])
    assert frame(original).getpixel((0, 0)) == (0, 0, 0)
    assert frame(original).getpixel((112, 112)) == (160, 160, 160)
    assert list(EpochSampler(16, 42)) == list(EpochSampler(16, 42))
    rows[0]["label_id"] = 3
    with pytest.raises(ValueError):
        MRIImages(rows, root=tmp_path)


@pytest.mark.skipif(not MANIFEST.exists(), reason="Dataset not downloaded")
def test_real_manifest_and_loader():
    rows = read_manifest()
    assert len({row["group_id"] for row in rows}) == len(rows)
    assert len({row["sha256"] for row in rows}) == len(rows)
    assert len(Counter((row["label"], row["split"]) for row in rows)) == 12
    assert all(row["path"].startswith("Testing/" if row["split"] == "test" else "Training/") for row in rows)
    sample = read_manifest(split="validation")[::60]
    assert all(sha256(DATA / row["path"]) == row["sha256"] for row in sample)
    images, labels = next(iter(make_loader(sample, 8)))
    repeat, _ = next(iter(make_loader(sample, 8)))
    assert images.shape == (8, 3, 224, 224)
    assert torch.equal(images, repeat)
    assert labels.tolist() == [int(row["label_id"]) for row in sample[:8]]
