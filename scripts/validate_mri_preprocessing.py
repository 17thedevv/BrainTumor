"""Đối chiếu cách lấy lát và chuẩn hóa trên Validation, với checkpoint cố định."""

from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import h5py
import joblib
from nibabel.affines import obliquity
import numpy as np
from PIL import Image
from scipy.ndimage import label as components
import torch

from scripts.download_external_mri import PLAN as EXTERNAL_PLAN
from scripts.patient_benchmark import OUTPUT as STUDY, metrics, verified_lock, verify_images
from scripts.prepare_external_mri import LOCK as EXTERNAL_LOCK, MANIFEST as EXTERNAL_MANIFEST, physical_frame
from scripts.prepare_gazi import GAZI, TUMOR_LABELS, load_volume
from scripts.prepare_patient_benchmark import ARCHIVES, FIGSHARE, MANIFEST as STUDY_MANIFEST
from src.common import CLASSES, DATA, ROOT, read_json, read_manifest, sha256, write_csv, write_json
from src.data import frame, to_tensor
from src.feature_fusion import build_encoder, texture_features
from src.fusion_inference import prepare_image
from src.inference import restore_model
from src.train import load_checkpoint

PLAN = ROOT / "configs/mri_preprocessing_validation_v1.json"
OUTPUT = ROOT / "experiments/MRI-PREPROCESSING-VAL-V1"
LABEL_IDS = range(len(CLASSES))


def sealed_results():
    files = [EXTERNAL_PLAN, EXTERNAL_LOCK, EXTERNAL_MANIFEST, STUDY_MANIFEST, STUDY / "lock.json"]
    for directory in (STUDY / "test", EXTERNAL_LOCK.parent / "test"):
        files.extend(sorted(path for path in directory.rglob("*") if path.is_file()))
    return {path.relative_to(ROOT).as_posix(): sha256(path) for path in files}


def intensity_limits(pixels, sample=False):
    data = pixels[::4, ::4, :] if sample else pixels
    positive = data[np.isfinite(data) & (data > 0)]
    if positive.size:
        low, high = np.percentile(positive, (1, 99))
        if high > low:
            return low, high
    raise ValueError("Dải cường độ hữu hạn không đủ cho chuẩn hóa.")


def window_pixels(plane, limits):
    low, high = limits
    normalized = np.nan_to_num((plane - low) / (high - low), nan=0.0, posinf=0.0, neginf=0.0)
    return np.rint(np.clip(normalized, 0, 1) * 255).astype(np.uint8)


def slice_indices(volume, limits, fraction, count, intensity_threshold):
    low, high = limits
    threshold = low + (high - low) * intensity_threshold
    sample = volume[::4, ::4, :]
    area = np.count_nonzero(np.isfinite(sample) & (sample >= threshold), axis=(0, 1))
    if area.max() == 0:
        raise ValueError("Không tìm thấy lát có tiền cảnh.")
    eligible = np.flatnonzero(area >= area.max() * fraction)
    positions = np.rint(np.linspace(0, len(eligible) - 1, min(count, len(eligible)))).astype(int)
    return eligible[positions]


def foreground_crop(image, threshold, margin):
    pixels = np.asarray(image)
    mask = pixels > threshold * int(pixels.max())
    groups, size = components(mask)
    if size == 0:
        return image
    areas = np.bincount(groups.ravel())
    areas[0] = 0
    y, x = np.where(groups == areas.argmax())
    left, right, top, bottom = x.min(), x.max() + 1, y.min(), y.max() + 1
    dx = round((right - left) * margin)
    dy = round((bottom - top) * margin)
    return image.crop((max(0, left - dx), max(0, top - dy),
                       min(image.width, right + dx), min(image.height, bottom + dy)))


def load_figshare_validation(rows):
    figshare = {Path(row["path"]).stem.lstrip("0"): row["path"] for row in rows if row["source"] == "Figshare"}
    out = {}
    with ExitStack() as stack:
        archives = {}
        for span, checksum in ARCHIVES.items():
            path = FIGSHARE / f"brainTumorDataPublic_{span}.zip"
            if sha256(path) != checksum:
                raise ValueError(f"ZIP Figshare khác bản đã dùng: {path}")
            archive = stack.enter_context(ZipFile(path))
            archives.update({Path(member).stem: (archive, member) for member in archive.namelist()})
        for entry, path in figshare.items():
            archive, member = archives[entry]
            with h5py.File(BytesIO(archive.read(member))) as record:
                pixels = record["cjdata"]["image"][()].T.astype(np.float32)
                mask_pixels = int(np.count_nonzero(record["cjdata"]["tumorMask"][()]))
            out[path] = Image.fromarray(window_pixels(pixels, intensity_limits(pixels))), mask_pixels
    return out


def gazi_validation(rows, plan, reference):
    grouped = defaultdict(list)
    for row in rows:
        if row["source"] == "Gazi":
            grouped[row["patient_id"].removeprefix("gazi-")].append(row)
    entries = defaultdict(dict)
    for row in read_manifest(GAZI / "volumes.csv"):
        if row["subject"] in grouped:
            entries[row["subject"]][row["sequence"]] = row
    cases, audit = {}, []
    for subject, original in grouped.items():
        info = entries[subject]
        header = load_volume(GAZI, info["t1w"])
        volume = header.get_fdata(dtype=np.float32, caching="unchanged")
        limits = intensity_limits(volume, sample=True)
        chosen = {
            "curated": np.array([int(Path(row["path"]).stem.rsplit("_z", 1)[1]) for row in original]),
            "wide": slice_indices(volume, limits, reference["foreground_min_fraction_of_peak"],
                                  reference["slices_per_patient"], reference["foreground_min_normalized_intensity"]),
            "tight": slice_indices(volume, limits, plan["tight_foreground_min_fraction_of_peak"],
                                   reference["slices_per_patient"], reference["foreground_min_normalized_intensity"]),
        }
        spacing = header.header.get_zooms()[:3]
        angles = np.rad2deg(obliquity(header.affine))
        mask = None
        if "dseg" in info:
            anatomy = load_volume(GAZI, info["dseg"])
            if anatomy.shape != header.shape or not np.allclose(anatomy.affine, header.affine, atol=1e-3, rtol=0):
                raise ValueError("Mask Validation khác lưới ảnh.")
            mask = np.count_nonzero(np.isin(np.asarray(anatomy.dataobj), TUMOR_LABELS), axis=(0, 1))
        for method, indexes in chosen.items():
            audit.append({
                "patient_id": original[0]["patient_id"], "label": original[0]["label"], "slice_rule": method,
                "slices": len(indexes), "slices_with_tumor": int(np.count_nonzero(mask[indexes])) if mask is not None else "",
                "first_slice": int(indexes.min()), "last_slice": int(indexes.max()), "volume_depth": volume.shape[2],
                "through_plane_mm": float(spacing[2]), "plane_obliquity_deg": float(angles[2]),
            })
        cases[subject] = original[0], volume, spacing[:2], limits, chosen
    return cases, audit


def views(rows, originals, figshare, gazi, config, plan):
    if config["id"] == "original":
        return rows, [originals[row["path"]] for row in rows]
    subset = [row for row in rows if row["source"] == "Figshare"]
    images = [figshare[row["path"]][0] if config["window"] == "slice" else originals[row["path"]] for row in subset]
    for row, volume, spacing, volume_limits, indexes in gazi.values():
        for index in indexes[config["gazi_slices"]]:
            plane = volume[:, :, index].T[::-1]
            bounds = intensity_limits(plane) if config["window"] == "slice" else volume_limits
            image = physical_frame(Image.fromarray(window_pixels(plane, bounds)), spacing)
            subset.append({**row, "path": f"{row['patient_id']}/axial-{index:03d}"})
            images.append(image)
    if config["crop"]:
        images = [foreground_crop(image, plan["foreground_crop_threshold"], plan["foreground_crop_margin"])
                  for image in images]
    return subset, images


class LockedModels:
    def __init__(self, study, device):
        self.device = device
        resnet, configuration, _ = restore_model(STUDY / study["selected"]["EXP-02"]["model"])
        self.size = configuration["size"]
        self.head = resnet.fc.to(device)
        resnet.fc = torch.nn.Identity()
        self.encoder = resnet.to(device)
        compact = load_checkpoint(STUDY / "validation/compact_encoder.pt")
        self.compact_size = compact["size"]
        self.compact = build_encoder(self.compact_size).to(device).eval()
        self.compact.load_state_dict(compact["encoder"])
        self.pipelines = {name: joblib.load(STUDY / study["selected"][name]["model"])
                          for name in ("FF-RESNET", "FF-COMPACT")}
        if any(tuple(model.classes_) != tuple(LABEL_IDS) for model in self.pipelines.values()):
            raise ValueError("Thứ tự lớp SVM khác checkpoint.")

    @torch.inference_mode()
    def scores(self, images):
        tensor = torch.stack([to_tensor(frame(image, self.size)) for image in images])
        encoded = torch.cat([self.encoder(batch.to(self.device)) for batch in tensor.split(32)])
        scores = {"EXP-02": self.head(encoded).cpu().numpy()}
        gray = np.stack([prepare_image(image, self.compact_size) for image in images])
        texture = texture_features(gray)
        compact = torch.from_numpy(gray[:, None]).float() / 255
        embeddings = {
            "FF-RESNET": encoded.cpu().numpy(),
            "FF-COMPACT": torch.cat([self.compact(batch.to(self.device)).cpu() for batch in compact.split(64)]).numpy(),
        }
        for name, features in embeddings.items():
            scores[name] = self.pipelines[name].decision_function(np.column_stack((texture, features)))
        return scores


def case_predictions(rows, scores, vote):
    by_case = defaultdict(list)
    for i, row in enumerate(rows):
        by_case[row["patient_id"]].append(i)
    output = []
    for patient, indices in sorted(by_case.items()):
        candidates = scores[indices]
        if vote == "top_half":
            leading = np.sort(candidates, axis=1)[:, -2:]
            margin = leading[:, 1] - leading[:, 0]
            keep = np.argsort(-margin, kind="stable")[:(len(indices) + 1) // 2]
            candidates = candidates[keep]
        calls = candidates.argmax(axis=1)
        predicted = int(np.bincount(calls, minlength=len(CLASSES)).argmax())
        row = rows[indices[0]]
        output.append({"patient_id": patient, "source": row["source"], "label": row["label"],
                       "prediction": CLASSES[predicted], "images": len(indices), "voted": len(calls)})
    return output


def summarize_cases(cases):
    label = [CLASSES.index(row["label"]) for row in cases]
    prediction = [CLASSES.index(row["prediction"]) for row in cases]
    stats = metrics(label, prediction)
    stats["recall_by_label"] = {
        name: sum(row["label"] == name and row["prediction"] == name for row in cases) / count
        for name, count in Counter(row["label"] for row in cases).items()
    }
    stats["accuracy_by_source"] = {
        name: sum(row["source"] == name and row["prediction"] == row["label"] for row in cases) / count
        for name, count in Counter(row["source"] for row in cases).items()
    }
    return stats


def main():
    torch.set_num_threads(4)
    plan = read_json(PLAN)
    if plan["split"] != "validation":
        raise ValueError("Script chỉ cho phép dùng Validation.")
    _, study, all_rows = verified_lock()
    rows = [row for row in all_rows if row["split"] == "validation"]
    verify_images(rows)
    before = sealed_results()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    write_json(OUTPUT / "run.json", {"time": datetime.now(timezone.utc).isoformat(),
                                    "plan_sha256": sha256(PLAN), "script_sha256": sha256(__file__),
                                    "sealed_before": before, "validation_images": len(rows)})
    originals = {}
    for row in rows:
        with Image.open(DATA / row["path"]) as source:
            originals[row["path"]] = source.convert("L")
    figshare = load_figshare_validation(rows)
    gazi, audit = gazi_validation(rows, plan, read_json(EXTERNAL_PLAN))
    write_csv(OUTPUT / "gazi_slice_audit.csv", audit[0].keys(), audit)
    write_json(OUTPUT / "figshare_mask_audit.json",
               {"images": len(figshare), "slices_with_mask": sum(mask > 0 for _, mask in figshare.values())})
    cases = {(row["patient_id"], row["label"]) for row in rows}
    print(f"Validation: {len(rows)} lát, {len(cases)} ca, gồm {len(gazi)} ca có volume Gazi.", flush=True)
    model = LockedModels(study, torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    reference = plan["variants"][0]
    controls = [{"id": "original", "vote": "all"}, {**reference, "id": "gazi_curated_window", "gazi_slices": "curated"}]
    results = {}
    cache = {}
    for config in [*controls, *plan["variants"]]:
        name = config["id"]
        key = tuple(config.get(field) for field in ("gazi_slices", "window", "crop"))
        if key not in cache:
            view_rows, images = views(rows, originals, figshare, gazi, config, plan)
            cache[key] = view_rows, model.scores(images)
        view_rows, scores = cache[key]
        print(f"{name} | {len(view_rows)} lát", flush=True)
        results[name] = {}
        for pipeline, values in scores.items():
            if name == "original":
                saved = read_manifest(STUDY / "validation" / f"{pipeline}-images.csv")
                expected = [(row["path"], row["prediction"]) for row in saved]
                actual = [(row["path"], CLASSES[i]) for row, i in zip(view_rows, values.argmax(axis=1), strict=True)]
                if actual != expected:
                    raise ValueError(f"Không tái tạo dự đoán Validation đã lưu: {pipeline}")
            predicted = case_predictions(view_rows, values, config["vote"])
            if {(row["patient_id"], row["label"]) for row in predicted} != cases:
                raise ValueError(f"Tập ca Validation thay đổi: {name}")
            write_csv(OUTPUT / f"{name}-{pipeline}-patients.csv", predicted[0].keys(), predicted)
            stats = summarize_cases(predicted)
            results[name][pipeline] = stats
            print(f"  {pipeline} | Macro F1 {stats['macro_f1']:.4%} | Recall meningioma {stats['meningioma_recall']:.4%}",
                  flush=True)

    def ranking(config):
        stats = results[config["id"]]
        return tuple(round(np.mean([stats[name][key] for name in plan["models"]]), 12)
                     for key in ("macro_f1", "meningioma_recall"))

    winner = max(plan["variants"], key=ranking)["id"]
    after = sealed_results()
    if before != after:
        raise RuntimeError("Tệp Test đã khóa thay đổi.")
    write_json(OUTPUT / "results.json", {"selection": plan["selection"], "winner": winner,
                                        "results": results, "sealed_after": after})
    print(f"Chọn {winner}. Tái tạo 827/827 nhãn Validation cho từng pipeline. Đã đối chiếu {len(after)} SHA-256 Test.", flush=True)


if __name__ == "__main__":
    main()
