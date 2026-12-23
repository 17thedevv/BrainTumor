"""Trích lát axial và khóa manifest Test ngoài nguồn trước khi suy luận."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from io import BytesIO
from pathlib import PurePosixPath
import time
from zipfile import ZipFile

import nibabel as nib
import numpy as np
from PIL import Image

from scripts.download_external_mri import PLAN, RAW, fetch_case, ranked_cases
from scripts.patient_benchmark import verified_lock
from scripts.prepare_patient_benchmark import scan
from src.audit import duplicate_groups
from src.common import CLASSES, DATA, MANIFEST as MRI_V1, METRICS, ROOT, read_json, read_manifest, sha256, write_csv, write_json

MANIFEST = ROOT / "data/manifests/external_mri_v1.csv"
LOCK = ROOT / "experiments/EXTERNAL-MRI-V1/input_lock.json"
IMAGES = ROOT / "data/processed/external_mri_v1/axial"


class IneligibleCase(ValueError):
    """Ca không thỏa tiêu chí đầu vào được công bố trước khi đánh giá."""


def tcga_volume(archive, case):
    prefix = f"kaggle_3m/{case.reference}/{case.reference}_"
    names = sorted((name for name in archive.namelist()
                    if name.startswith(prefix) and name.endswith(".tif") and not name.endswith("_mask.tif")),
                   key=lambda name: int(PurePosixPath(name).stem.rsplit("_", 1)[-1]))
    slices = []
    has_contrast = False
    for name in names:
        with Image.open(BytesIO(archive.read(name))) as image:
            pixels = np.asarray(image)
        if pixels.ndim != 3 or pixels.shape[2] != 3:
            raise IneligibleCase("TIFF không có đủ ba kênh.")
        has_contrast |= bool(np.any(pixels[..., 2] != pixels[..., 1]))
        slices.append(np.flipud(pixels[..., 2]).T)
    if not has_contrast:
        raise IneligibleCase("Kênh CE-T1w được thay bằng FLAIR trong bản phát hành.")
    return np.stack(slices, axis=-1), (1, 1)


def nifti_volume(path):
    original = nib.as_closest_canonical(nib.squeeze_image(nib.load(path)))
    if len(original.shape) != 3 or nib.aff2axcodes(original.affine) != ("R", "A", "S"):
        raise IneligibleCase("Thể tích MRI khác lưới 3D hướng RAS.")
    return original.get_fdata(dtype=np.float32, caching="unchanged"), original.header.get_zooms()[:2]


def axial_window(volume, plan):
    if volume.ndim != 3:
        raise IneligibleCase("Cần thể tích MRI 3D.")
    sampled = volume[::4, ::4, :]
    positive = sampled[(sampled > 0) & np.isfinite(sampled)]
    if not positive.size:
        raise IneligibleCase("Thể tích không có tiền cảnh hữu hạn.")
    low, high = np.percentile(positive, plan["intensity_percentiles_positive"])
    if high <= low:
        raise IneligibleCase("Thể tích đồng nhất sau lượng tử hóa.")
    cutoff = low + (high - low) * plan["foreground_min_normalized_intensity"]
    area = np.count_nonzero(np.isfinite(sampled) & (sampled >= cutoff), axis=(0, 1))
    eligible = np.flatnonzero(area >= area.max() * plan["foreground_min_fraction_of_peak"])
    count = plan["slices_per_patient"]
    if area.max() == 0 or len(eligible) < count:
        raise IneligibleCase("Không đủ lát axial có tiền cảnh.")
    return low, high, eligible[np.rint(np.linspace(0, len(eligible) - 1, count)).astype(int)]


def physical_frame(image, spacing):
    width, height = image.size
    physical = (width * spacing[0], height * spacing[1])
    scale = max(image.size) / max(physical)
    size = tuple(max(1, round(length * scale)) for length in physical)
    return image if size == image.size else image.resize(size, Image.Resampling.BILINEAR)


def materialize(case, plan, archive):
    path = fetch_case(case, plan) if case.label != "glioma" else case.path
    volume, spacing = tcga_volume(archive, case) if case.label == "glioma" else nifti_volume(path)
    low, high, eligible = axial_window(volume, plan)
    directory = IMAGES / case.label / case.patient_id
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in eligible:
        window = np.nan_to_num((volume[:, :, index] - low) / (high - low), nan=0.0, posinf=0.0, neginf=0.0)
        pixels = np.rint(np.clip(window, 0, 1) * 255).astype(np.uint8)
        image = physical_frame(Image.fromarray(np.flipud(pixels.T)), spacing)
        file = directory / f"axial-{index:03d}.png"
        image.save(file)
        rows.append(scan((case.patient_id, case.label, case.source, file)))
    checksum = plan["sources"]["glioma"]["archive_sha256"] if case.label == "glioma" else sha256(path)
    return rows, checksum


def cross_cohort_collisions(development, external):
    all_rows = [*development, *external]
    external_ids = {row["patient_id"] for row in external}
    blocked = set()

    def flag(group):
        cases = {row["patient_id"] for row in group}
        if len(cases) > 1:
            blocked.update(cases & external_ids)

    clusters, accepted, _ = duplicate_groups(all_rows)
    for cluster in clusters:
        flag(cluster)
    exact = {}
    for row in all_rows:
        for size, key in row["model_pixels"].items():
            exact.setdefault((size, key), []).append(row)
    for rows in exact.values():
        flag(rows)
    external_paths = {row["path"] for row in external}
    pairs = [edge for edge in accepted if edge["image_a"] in external_paths or edge["image_b"] in external_paths]
    return blocked, pairs


def export_rows(rows):
    return [{
        "path": row["path"], "patient_id": row["patient_id"], "group_id": row["patient_id"],
        "label": row["label"], "label_id": CLASSES.index(row["label"]), "source": row["origin"],
        "sha256": row["sha256"], "split": "test",
    } for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-retrieval", type=int, default=0, metavar="SECONDS",
                        help="Chờ tải song song các ca đã xếp trước. Bằng 0 để chuẩn bị và tải nối tiếp.")
    args = parser.parse_args()
    if MANIFEST.exists() or LOCK.exists():
        raise ValueError("Manifest ngoài nguồn đã được khóa.")
    plan = read_json(PLAN)
    study_path, study, study_rows = verified_lock()
    if plan["labels"] != list(CLASSES) or any(name not in study["selected"] for name in plan["models"]):
        raise ValueError("Kế hoạch không khớp thứ tự nhãn và checkpoint nguồn.")
    candidates = ranked_cases(plan)
    cohort = {label: [] for label in CLASSES}
    evidence = {}
    exclusions = []
    iterators = {label: iter(candidates[label]) for label in CLASSES}
    prefetched = {case.patient_id for label in CLASSES for case in candidates[label][:plan["patients_per_label"]]}
    # Rà cả benchmark phát triển và MRI v1 do kết quả MRI v1 đã định hướng thiết kế.
    known = {row["path"]: (f"development-{row['group_id']}", row["label"], "development", (DATA / row["path"]).resolve())
             for row in [*read_manifest(MRI_V1), *study_rows]}
    with ThreadPoolExecutor(max_workers=4) as executor:
        development = list(executor.map(scan, known.values()))
    print(f"Đã rà {len(development)} ảnh từ các benchmark đã dùng phát triển.", flush=True)
    while True:
        for label in CLASSES:
            with (ZipFile(RAW / "tcga_lgg.zip") if label == "glioma" else nullcontext()) as archive:
                while len(cohort[label]) < plan["patients_per_label"]:
                    candidate = next(iterators[label], None)
                    if candidate is None:
                        raise ValueError(f"Không đủ ca đạt yêu cầu cho nhãn {label}.")
                    if args.wait_retrieval and candidate.patient_id in prefetched and not candidate.path.exists():
                        deadline = time.monotonic() + args.wait_retrieval
                        print(f"Chờ tệp {candidate.patient_id} từ lượt tải.", flush=True)
                        while not candidate.path.exists():
                            if time.monotonic() >= deadline:
                                raise TimeoutError(f"Hết thời gian chờ {candidate.path}")
                            time.sleep(3)
                    try:
                        slices, checksum = materialize(candidate, plan, archive)
                    except IneligibleCase as error:
                        exclusions.append({"patient_id": candidate.patient_id, "reason": str(error)})
                        print(f"Bỏ {candidate.patient_id}: {error}", flush=True)
                        continue
                    cohort[label].append((candidate.patient_id, slices))
                    evidence[candidate.patient_id] = {"source": candidate.source, "label": label,
                                                      "reference": candidate.reference, "source_sha256": checksum}
                    print(f"Đã chọn lát {candidate.patient_id} ({len(cohort[label])}/{plan['patients_per_label']})", flush=True)
        slices = [row for label in CLASSES for _, patient_slices in cohort[label] for row in patient_slices]
        blocked, pairs = cross_cohort_collisions(development, slices)
        if not blocked:
            break
        for key in sorted(blocked):
            exclusions.append({"patient_id": key, "reason": "Trùng hoặc gần trùng với ảnh ở ca khác."})
            evidence.pop(key)
            print(f"Bỏ {key}: trùng hoặc gần trùng với ảnh ở ca khác.", flush=True)
        for label in CLASSES:
            cohort[label] = [(key, images) for key, images in cohort[label] if key not in blocked]
    out = export_rows(slices)
    write_csv(MANIFEST, out[0].keys(), out)
    source_files = [RAW / name for name in ("meningioma_index.json", "pituitary-tumor_index.json", "ds000030_participants.tsv")]
    details = {
        "plan_sha256": sha256(PLAN), "development_lock_sha256": sha256(study_path),
        "manifest_sha256": sha256(MANIFEST), "models": plan["models"],
        "cases_by_label": Counter(case["label"] for case in evidence.values()),
        "images": len(out), "cases": evidence, "exclusions": exclusions,
        "development_images_screened": len(development), "detected_cross_case_overlap": 0,
        "detected_pairs_involving_external": len(pairs),
        "source_index_sha256": {path.name: sha256(path) for path in source_files},
    }
    write_json(LOCK, details)
    write_json(METRICS / "external_mri_v1_preparation.json", details)
    print(f"Đã khóa {len(evidence)} ca và {len(out)} lát Test: {sha256(MANIFEST)}", flush=True)


if __name__ == "__main__":
    main()
