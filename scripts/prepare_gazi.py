"""Trích lát T1w của Gazi, rà trùng và mở rộng riêng Train."""

import argparse
import csv
import hashlib
import io
import os
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageOps

from scripts.download_gazi import DATASET_URL, GAZI
from src.audit import MAX_DISTANCE, MIN_SSIM, duplicate_groups, fingerprint, structural_similarity
from src.common import CLASSES, DATA, MANIFEST, METRICS, ROOT, read_manifest, sha256, write_csv, write_json
from src.data import frame


SLICE_ROOT = ROOT / "data" / "processed" / "gazi-brains-v2" / "axial-t1"
SIZES = (48, 72)
# Nhãn vùng u theo Bảng 2 của bài mô tả: phần không tăng quang, tăng quang và hoại tử.
TUMOR_LABELS = (7, 9, 10)
MAX_SLICES = 8
MIN_CORE_FRACTION = 0.05
MIN_CONTROL_FOREGROUND = 0.5
SOURCE_LABELS = "https://doi.org/10.1186/s12911-024-02699-6"


def load_volume(source, row):
    archive_path = source / row["archive"]
    if sha256(archive_path) != row["sha256"]:
        raise ValueError(f"SHA-256 không khớp: {archive_path}")
    with zipfile.ZipFile(archive_path) as archive:
        image = nib.Nifti1Image.from_bytes(archive.read(row["member"]))
    return nib.as_closest_canonical(image)


def select_slices(volume, mask):
    if mask is not None:
        area = np.count_nonzero(np.isin(mask, TUMOR_LABELS), axis=(0, 1))
        eligible = np.flatnonzero(area >= max(1, np.ceil(MIN_CORE_FRACTION * area.max())))
    else:
        area = np.count_nonzero(volume > 0, axis=(0, 1))
        eligible = np.flatnonzero(area >= max(1, np.ceil(MIN_CONTROL_FOREGROUND * area.max())))
        if len(eligible) > MAX_SLICES:
            margin = min(len(eligible) // 8, (len(eligible) - MAX_SLICES) // 2)
            eligible = eligible[margin:len(eligible) - margin]
    indices = np.linspace(0, len(eligible) - 1, min(MAX_SLICES, len(eligible))).round().astype(int)
    return eligible[indices], area, len(eligible)


def signature(image):
    pixels = image.convert("RGB")
    width, height = pixels.size
    model_inputs = []
    for size in SIZES:
        gray = np.asarray(frame(pixels, size).convert("L"), dtype=np.float32)
        span = float(np.ptp(gray))
        scaled = np.round((gray - gray.min()) * (255 / span)).astype(np.uint8) if span else gray
        model_inputs.append(hashlib.sha256(scaled.tobytes()).digest())
    return {
        "pixels": hashlib.sha256(f"{width}x{height}:".encode() + pixels.tobytes()).digest(),
        "phash": fingerprint(pixels),
        "thumbnail": np.asarray(pixels.convert("L").resize((64, 64), Image.Resampling.LANCZOS),
                                dtype=np.float32) / 255,
        "model_inputs": tuple(model_inputs),
    }


def extract_case(source, entries):
    info = entries["t1w"]
    case, label = info["subject"], info["label"]
    image = load_volume(source, info)
    volume = image.get_fdata(dtype=np.float32)
    if not np.isfinite(volume).all() or np.count_nonzero(volume > 0) == 0:
        raise ValueError(f"Volume không sử dụng được: {case}")
    mask = None
    if label == "glioma":
        segmentation = load_volume(source, entries["dseg"])
        if segmentation.shape != image.shape or not np.allclose(segmentation.affine, image.affine, atol=1e-3, rtol=0):
            raise ValueError(f"Mask và T1w lệch lưới: {case}")
        mask = np.asanyarray(segmentation.dataobj)
    indices, areas, eligible = select_slices(volume, mask)
    low, high = np.percentile(volume[volume > 0], (1, 99))
    if high <= low:
        raise ValueError(f"Khoảng cường độ không hợp lệ: {case}")
    slices = []
    for index in indices:
        plane = volume[:, :, index].T[::-1]
        pixels = np.round(np.clip((plane - low) / (high - low), 0, 1) * 255).astype(np.uint8)
        if np.ptp(pixels) == 0:
            raise ValueError(f"Lát đã chọn đồng màu: {case} z={index}")
        picture = Image.fromarray(pixels)
        with io.BytesIO() as buffer:
            picture.save(buffer, format="PNG")
            contents = buffer.getvalue()
        name = f"{case}_z{index:03d}.png"
        slices.append({
            "path": f"{case}/{name}", "subject": case, "label": label, "origin": "gazi-v2", "slice": int(index),
            "tumor_pixels": int(areas[index]) if mask is not None else None,
            "sha256": hashlib.sha256(contents).hexdigest(), "png": contents, **signature(picture),
        })
    return slices, {"subject": case, "label": label, "volume_slices": image.shape[2],
                    "eligible_slices": eligible, "selected_slices": len(slices)}


def bands(value):
    return [(band, (value >> (13 * band)) & 8191) for band in range(5)]


def reference_signature(path):
    with Image.open(path) as image:
        return {"path": path.relative_to(DATA).as_posix(), **signature(ImageOps.exif_transpose(image))}


def legacy_matches(candidates):
    legacy_paths = sorted(path for path in DATA.rglob("*") if path.is_file())
    with ThreadPoolExecutor(max_workers=6) as executor:
        legacy = list(executor.map(reference_signature, legacy_paths))
    print(f"Đã lập dấu vân tay {len(legacy)} ảnh MRI v1, gồm cả ảnh đã loại khi audit.", flush=True)
    band_index = defaultdict(list)
    exact = defaultdict(list)
    for index, old in enumerate(legacy):
        for band in bands(old["phash"]):
            band_index[band].append(index)
        for position, digest in enumerate((old["pixels"], *old["model_inputs"])):
            exact[position, digest].append(index)

    matches = []
    for row in candidates:
        known = {}
        for position, digest in enumerate((row["pixels"], *row["model_inputs"])):
            kind = ("pixel_exact", "input_48_exact", "input_72_exact")[position]
            for index in exact[position, digest]:
                known.setdefault(index, kind)
        nearby = set().union(*(band_index[band] for band in bands(row["phash"])))
        for index in nearby.difference(known):
            old = legacy[index]
            if ((row["phash"] ^ old["phash"]).bit_count() <= MAX_DISTANCE
                    and structural_similarity(row["thumbnail"], old["thumbnail"]) >= MIN_SSIM):
                known[index] = "near"
        matches.extend({"subject": row["subject"], "slice": row["path"], "legacy": legacy[index]["path"], "kind": kind}
                       for index, kind in sorted(known.items()))
    return matches, len(legacy)


def deduplicate_gazi(candidates):
    groups, _, _ = duplicate_groups(candidates)
    input_labels = defaultdict(set)
    for row in candidates:
        for index, digest in enumerate(row["model_inputs"]):
            input_labels[index, digest].add(row["label"])
    kept, rejected, seen = [], [], set()
    for group in groups:
        seen_in_group = False
        multiple_labels = len({row["label"] for row in group}) > 1
        for row in sorted(group, key=lambda item: item["path"]):
            keys = set(enumerate(row["model_inputs"]))
            if multiple_labels or any(len(input_labels[key]) > 1 for key in keys):
                reason = "xung_dot_nhan"
            elif seen_in_group or keys & seen:
                reason = "trung_noi_bo"
            else:
                kept.append(row)
                seen.update(keys)
                seen_in_group = True
                continue
            rejected.append({"subject": row["subject"], "slice": row["path"], "reason": reason})
    return kept, rejected


def prepare(source, base_path, destination, evidence):
    if destination.exists():
        raise FileExistsError(destination)
    locked_hash, base_hash = sha256(MANIFEST), sha256(base_path)
    locked, base = read_manifest(), read_manifest(base_path)
    held = [row for row in locked if row["split"] != "train"]
    if [row for row in base if row["split"] != "train"] != held:
        raise ValueError("Validation và Test của bản nền phải khớp manifest khóa.")
    by_subject = defaultdict(dict)
    with (source / "volumes.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            by_subject[row["subject"]][row["sequence"]] = row
    if len(by_subject) != 100 or sum(map(len, by_subject.values())) != 150:
        raise ValueError("Chưa xác minh đủ 100 T1w và 50 mask glioma.")

    candidates, cases = [], []
    for subject, entries in by_subject.items():
        slices, detail = extract_case(source, entries)
        candidates.extend(slices)
        cases.append(detail)
        print(f"{subject} {detail['label']} | đủ điều kiện {detail['eligible_slices']} | chọn {len(slices)}", flush=True)
    matches, legacy_count = legacy_matches(candidates)
    blocked = {row["subject"] for row in matches}
    kept, rejected = deduplicate_gazi([row for row in candidates if row["subject"] not in blocked])
    if not kept:
        raise ValueError("Không có lát Gazi đủ điều kiện sau khi rà trùng.")
    print(f"Lát đã chọn {len(candidates)} | ca có cặp với MRI v1 {len(blocked)} | giữ {len(kept)}", flush=True)

    additions, slice_rows = [], []
    for row in kept:
        image_path = SLICE_ROOT / row["path"]
        image_path.parent.mkdir(parents=True, exist_ok=True)
        if image_path.exists():
            if sha256(image_path) != row["sha256"]:
                raise ValueError(f"Lát có sẵn khác SHA-256: {image_path}")
        else:
            temporary = image_path.with_suffix(".tmp")
            temporary.write_bytes(row["png"])
            temporary.replace(image_path)
        # Trường path được đọc tương đối với data/raw/mri-v1 như manifest gốc.
        path = Path(os.path.relpath(image_path, DATA)).as_posix()
        additions.append({"path": path, "label": row["label"], "label_id": CLASSES.index(row["label"]),
                          "sha256": row["sha256"], "group_id": f"gazi-v2:{row['subject']}", "split": "train"})
        slice_rows.append({"path": path, "subject": row["subject"], "label": row["label"],
                           "slice": row["slice"], "tumor_pixels": row["tumor_pixels"]})
    result = [row for row in base if row["split"] == "train"] + additions + held
    if len({row["path"] for row in result}) != len(result) or {row["group_id"] for row in additions} & {row["group_id"] for row in base}:
        raise ValueError("Xung đột path hoặc mã ca với manifest nền.")
    if sha256(MANIFEST) != locked_hash or sha256(base_path) != base_hash:
        raise ValueError("Manifest đầu vào thay đổi trong quá trình chuẩn bị.")
    counts = Counter(row["subject"] for row in kept)
    for row in cases:
        row.update(retained_slices=counts[row["subject"]], blocked_legacy_match=row["subject"] in blocked)
    write_csv(evidence / "cases.csv", tuple(cases[0]), cases)
    write_csv(evidence / "slices.csv", ("path", "subject", "label", "slice", "tumor_pixels"), slice_rows)
    write_csv(evidence / "legacy_matches.csv", ("subject", "slice", "legacy", "kind"), matches)
    write_csv(evidence / "gazi_excluded.csv", ("subject", "slice", "reason"), rejected)
    write_csv(destination, tuple(base[0]), result)
    summary = {
        "source": DATASET_URL, "mask_labels_source": SOURCE_LABELS, "base_manifest": str(base_path),
        "base_manifest_sha256": base_hash, "locked_manifest_sha256": locked_hash,
        "manifest": str(destination), "manifest_sha256": sha256(destination),
        "sequence": "T1w", "plane": "axial RAS", "glioma_mask_labels": TUMOR_LABELS,
        "max_slices_per_case": MAX_SLICES, "min_core_fraction_of_peak": MIN_CORE_FRACTION,
        "min_control_foreground_of_peak": MIN_CONTROL_FOREGROUND, "window_percentiles_positive": [1, 99],
        "base_train_count": sum(row["split"] == "train" for row in base),
        "split_sizes": Counter(row["split"] for row in result),
        "gazi_added_by_label": Counter(row["label"] for row in kept), "gazi_cases_added": len(counts),
        "gazi_cases_added_by_label": Counter(label for _, label in {(row["subject"], row["label"]) for row in kept}),
        "gazi_cases_downloaded": len(cases), "gazi_candidate_slices": len(candidates),
        "gazi_cases_without_eligible_slices": [row["subject"] for row in cases if row["selected_slices"] == 0],
        "legacy_images_compared": legacy_count, "legacy_matched_pairs": len(matches),
        "cases_blocked_by_legacy_match": sorted(blocked),
        "gazi_slices_rejected_internally": Counter(row["reason"] for row in rejected),
        "holdout_rows_identical": True, "phash_hamming_max": MAX_DISTANCE, "ssim_foreground_min": MIN_SSIM,
    }
    write_json(evidence / "summary.json", summary)
    print(f"Đã ghi manifest {destination}. Số ảnh theo tập {dict(summary['split_sizes'])}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=GAZI)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=METRICS / "gazi_v2_t1")
    args = parser.parse_args()
    prepare(args.source, args.base_manifest, args.manifest, args.evidence)
