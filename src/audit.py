import argparse
import hashlib
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy.fft import dctn
from scipy.ndimage import gaussian_filter

from src.common import (
    CLASSES, DATA, FIGURES, MANIFEST, METRICS, SEED, sha256, write_csv, write_json,
)

MAX_DISTANCE = 4
MIN_SSIM = 0.92
SPLITS = ("train", "validation", "test")


def fingerprint(image):
    pixels = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    frequencies = dctn(pixels, norm="ortho")[:8, :8].flatten()[1:]
    return int.from_bytes(np.packbits(frequencies > np.median(frequencies)).tobytes(), "big") >> 1


def inspect(root, path):
    relative = path.relative_to(root)
    result = {"path": relative.as_posix()}
    if len(relative.parts) != 3 or relative.parts[0] not in ("Training", "Testing"):
        return result | {"issue": "unexpected_path"}
    split, label, _ = relative.parts
    if label not in CLASSES:
        return result | {"issue": "unknown_label"}
    try:
        with Image.open(path) as file:
            image = ImageOps.exif_transpose(file).convert("RGB")
            width, height = image.size
            extrema = image.getextrema()
            return result | {
                "origin": split, "label": label, "sha256": sha256(path),
                "pixels": hashlib.sha256(f"{width}x{height}:".encode() + image.tobytes()).hexdigest(),
                "phash": fingerprint(image),
                "thumbnail": np.asarray(
                    image.convert("L").resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float32,
                ) / 255.0,
                "width": width, "height": height, "format": file.format, "mode": file.mode,
                "uniform": all(low == high for low, high in extrema),
            }
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        return result | {"issue": "unreadable", "detail": str(error)}


def structural_similarity(a, b):
    a_mean = gaussian_filter(a, 1.2)
    b_mean = gaussian_filter(b, 1.2)
    variance = gaussian_filter(a * a + b * b, 1.2) - a_mean**2 - b_mean**2
    covariance = gaussian_filter(a * b, 1.2) - a_mean * b_mean
    luminance = (2 * a_mean * b_mean + 0.01**2) / (a_mean**2 + b_mean**2 + 0.01**2)
    structure = (2 * covariance + 0.03**2) / (variance + 0.03**2)
    foreground = np.maximum(a_mean, b_mean) > 0.05
    return float((luminance * structure)[foreground].mean()) if foreground.any() else 0.0


def duplicate_groups(rows):
    parent = list(range(len(rows)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    buckets = defaultdict(list)
    exact = defaultdict(list)
    edges = []
    rejected = []
    for index, row in enumerate(rows):
        # Five disjoint bands guarantee a candidate for every Hamming distance <= 4.
        bands = [(band, (row["phash"] >> (13 * band)) & 8191) for band in range(5)]
        candidates = set(exact[row["pixels"]])
        for band in bands:
            candidates.update(buckets[band])
            buckets[band].append(index)
        exact[row["pixels"]].append(index)
        for candidate in sorted(candidates):
            other = rows[candidate]
            distance = (row["phash"] ^ other["phash"]).bit_count()
            pixel_exact = row["pixels"] == other["pixels"]
            if not pixel_exact and distance > MAX_DISTANCE:
                continue
            similarity = 1.0 if pixel_exact else structural_similarity(row["thumbnail"], other["thumbnail"])
            edge = {
                "image_a": other["path"], "image_b": row["path"],
                "label_a": other["label"], "label_b": row["label"],
                "origin_a": other["origin"], "origin_b": row["origin"],
                "pixel_exact": pixel_exact, "ssim_foreground": round(similarity, 6),
                "file_exact": row["sha256"] == other["sha256"], "p_distance": distance,
            }
            if similarity >= MIN_SSIM:
                parent[root(index)] = root(candidate)
                edges.append(edge)
            else:
                rejected.append(edge)
    components = defaultdict(list)
    for index, row in enumerate(rows):
        components[root(index)].append(row)
    return list(components.values()), edges, rejected


def make_splits(groups, seed):
    eligible = []
    excluded = []
    for group in groups:
        ordered = sorted(group, key=lambda row: (row["origin"] != "Testing", row["path"]))
        if len({row["label"] for row in group}) > 1:
            excluded.extend({"path": row["path"], "reason": "conflicting_group"} for row in ordered)
            continue
        representative, *duplicates = ordered
        eligible.append({
            "path": representative["path"], "label": representative["label"],
            "label_id": CLASSES.index(representative["label"]), "sha256": representative["sha256"],
            "group_id": representative["path"],
            "split": "test" if representative["origin"] == "Testing" else "train",
        })
        excluded.extend({"path": row["path"], "reason": "duplicate_group"} for row in duplicates)
    rng = random.Random(seed)
    for label in CLASSES:
        train = sorted(
            (row for row in eligible if row["split"] == "train" and row["label"] == label),
            key=lambda row: row["path"],
        )
        for row in rng.sample(train, round(0.15 * len(train))):
            row["split"] = "validation"
    return sorted(eligible, key=lambda row: (SPLITS.index(row["split"]), row["path"])), excluded


def plot_distribution(raw, final):
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
    for axis, groups, title in zip(axes, (raw, final), ("Dữ liệu gốc", "Sau kiểm tra trùng"), strict=True):
        offset = (len(groups) - 1) / 2
        for index, (split, counts) in enumerate(groups.items()):
            xs = np.arange(len(CLASSES)) + (index - offset) * 0.25
            bars = axis.bar(xs, [counts.get(label, 0) for label in CLASSES], width=0.24, label=split)
            axis.bar_label(bars, fontsize=8, padding=2)
        axis.set_xticks(range(len(CLASSES)), CLASSES, rotation=15)
        axis.set_title(title)
        axis.legend()
        axis.margins(y=0.12)
    axes[0].set_ylabel("Số ảnh")
    figure.savefig(FIGURES / "dataset.png", dpi=160)
    plt.close(figure)


def plot_conflicts(root, edges, name):
    conflicts = sorted(
        (edge for edge in edges if edge["label_a"] != edge["label_b"]),
        key=lambda edge: (not edge["pixel_exact"], edge["p_distance"], edge["image_a"]),
    )
    # Select different images for a readable contact sheet.
    examples = []
    seen = set()
    for edge in conflicts:
        pair = edge["image_a"], edge["image_b"]
        if not seen.intersection(pair):
            examples.append(edge)
            seen.update(pair)
        if len(examples) == 6:
            break
    if not examples:
        (FIGURES / name).unlink(missing_ok=True)
        return
    figure, axes = plt.subplots(2, len(examples), figsize=(2.6 * len(examples), 5), squeeze=False)
    for column, edge in enumerate(examples):
        for index, side in enumerate(("a", "b")):
            axis = axes[index, column]
            with Image.open(root / edge[f"image_{side}"]) as image:
                axis.imshow(ImageOps.exif_transpose(image), cmap="gray")
            axis.set_title(f'{edge[f"label_{side}"]} | d={edge["p_distance"]}, SSIM={edge["ssim_foreground"]:.2f}')
            axis.axis("off")
    figure.tight_layout()
    figure.savefig(FIGURES / name, dpi=140)
    plt.close(figure)


def audit(root=DATA, manifest=MANIFEST, seed=SEED):
    paths = sorted(path for path in root.rglob("*") if path.is_file())
    if not paths:
        raise FileNotFoundError(f"Không có dữ liệu tại {root}")
    with ThreadPoolExecutor(max_workers=6) as pool:
        inspected = list(pool.map(lambda path: inspect(root, path), paths))
    issues = [row for row in inspected if "issue" in row]
    valid = [row for row in inspected if "issue" not in row]
    raw_counts = {
        origin: dict(Counter(row["label"] for row in valid if row["origin"] == origin))
        for origin in ("Training", "Testing")
    }
    usable = [row for row in valid if not row["uniform"]]
    groups, edges, rejected = duplicate_groups(usable)
    rows, excluded = make_splits(groups, seed)
    if any(not any(row["split"] == split and row["label"] == label for row in rows)
           for split in SPLITS for label in CLASSES):
        raise ValueError("Không đủ ảnh cho tất cả các lớp trong từng tập.")
    assert len({row["group_id"] for row in rows}) == len(rows)
    assigned = {row["path"]: row["split"] for row in rows}
    cross_split = sum(
        edge["image_a"] in assigned and edge["image_b"] in assigned
        and assigned[edge["image_a"]] != assigned[edge["image_b"]]
        for edge in edges
    )
    assert cross_split == 0
    write_csv(manifest, ("path", "label", "label_id", "sha256", "group_id", "split"), rows)
    pair_columns = (
        "image_a", "image_b", "label_a", "label_b", "origin_a", "origin_b",
        "pixel_exact", "file_exact", "p_distance", "ssim_foreground",
    )
    write_csv(METRICS / "duplicate_pairs.csv", pair_columns, edges)
    write_csv(METRICS / "rejected_phash_pairs.csv", pair_columns, rejected)
    excluded += [{"path": row["path"], "reason": row["issue"]} for row in issues]
    excluded += [{"path": row["path"], "reason": "uniform_image"} for row in valid if row["uniform"]]
    write_csv(METRICS / "excluded.csv", ("path", "reason"), excluded)
    final = {split: dict(Counter(row["label"] for row in rows if row["split"] == split)) for split in SPLITS}
    report = {
        "seed": seed, "manifest_sha256": sha256(manifest), "files": len(paths),
        "raw_counts": raw_counts, "final_counts": final,
        "raw_formats": dict(Counter(row["format"] for row in valid)),
        "raw_modes": dict(Counter(row["mode"] for row in valid)),
        "dimensions": {
            key: {"min": min(row[key] for row in valid), "max": max(row[key] for row in valid),
                  "median": float(np.median([row[key] for row in valid]))}
            for key in ("width", "height")
        },
        "issues": issues, "excluded_by_reason": dict(Counter(row["reason"] for row in excluded)),
        "detected_pairs": len(edges),
        "identical_file_pairs": sum(edge["file_exact"] for edge in edges),
        "identical_pixel_pairs": sum(edge["pixel_exact"] for edge in edges),
        "near_only_pairs": sum(not edge["pixel_exact"] for edge in edges),
        "official_cross_split_pairs": sum(edge["origin_a"] != edge["origin_b"] for edge in edges),
        "cross_label_pairs": sum(edge["label_a"] != edge["label_b"] for edge in edges),
        "rejected_phash_pairs": len(rejected),
        "rejected_cross_label_pairs": sum(edge["label_a"] != edge["label_b"] for edge in rejected),
        "duplicate_groups": sum(len(group) > 1 for group in groups),
        "largest_group": max(map(len, groups)),
        "final_cross_split_pairs": cross_split,
        "p_hash_hamming_threshold": MAX_DISTANCE,
        "foreground_ssim_threshold": MIN_SSIM,
        "patient_ids_available": False,
    }
    write_json(METRICS / "dataset_audit.json", report)
    plot_distribution(raw_counts, final)
    plot_conflicts(root, edges, "label_conflicts_confirmed.png")
    plot_conflicts(root, rejected, "phash_false_candidates.png")
    print(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    audit(args.root, args.manifest)
