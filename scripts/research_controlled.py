"""Đối chứng đầu phân loại và cách gộp lát, chỉ dùng Train/Validation."""

from collections import Counter

import numpy as np
from PIL import Image
from scipy.special import softmax
import torch

from scripts.final_model_benchmark import OUTPUT as BENCHMARK, compare_cases
from scripts.research_generalization import OUTPUT, development, embeddings, patient_groups, patient_metrics, protected_files, targets
from scripts.texture_ablation_validation import load_images, validation_images
from scripts.validate_mri_preprocessing import LockedModels, foreground_crop, intensity_limits, window_pixels
from src.common import CLASSES, ROOT, read_json, read_manifest, sha256, write_csv, write_json
from src.train import save_checkpoint


PLAN = ROOT / "configs/generalization_research_v1.json"


def change_image(image, policy):
    gray = image.convert("L")
    if policy == "window":
        pixels = np.asarray(gray)
        return Image.fromarray(window_pixels(pixels, intensity_limits(pixels)))
    if policy == "crop":
        return foreground_crop(gray, 0.08, 0.12)
    pixels = np.asarray(gray, dtype=np.float32) / 255.0
    gamma = 0.75 if policy == "bright" else 1.40
    return Image.fromarray(np.rint(pixels ** gamma * 255).astype(np.uint8))


def patient_results(rows, logits, policy="majority"):
    groups = patient_groups(rows)
    predictions = []
    for ids in groups.values():
        scores = logits[ids]
        vote = scores.argmax(axis=1)
        if policy == "mean_probability":
            decision = softmax(scores, axis=1).mean(axis=0)
        elif policy == "top_half":
            ordered_scores = np.sort(scores, axis=1)
            margin = ordered_scores[:, -1] - ordered_scores[:, -2]
            indices = np.argsort(-margin, kind="stable")[:(len(ids) + 1) // 2]
            decision = np.bincount(vote[indices], minlength=len(CLASSES))
        else:
            decision = np.bincount(vote, minlength=len(CLASSES))
        row = rows[ids[0]]
        predictions.append({"patient_id": row["patient_id"], "source": row["source"], "truth": row["label"],
                            "prediction": CLASSES[int(np.argmax(decision))], "images": len(ids)})
    return patient_metrics(targets(predictions, "truth"), targets(predictions, "prediction")), predictions


def new_head(model):
    return torch.nn.Linear(model.head.in_features, model.head.out_features, device=model.device)


@torch.inference_mode()
def scores(model, data):
    return model(torch.as_tensor(data, device=next(model.parameters()).device)).cpu().numpy()


def train_head(model, features, labels, weights, plan, seed):
    head = new_head(model)
    head.load_state_dict(model.head.state_dict())
    optimizer = torch.optim.AdamW(head.parameters(), lr=plan["learning_rate"])
    generators = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 5000)
    x = [torch.as_tensor(feature, device=model.device) for feature in features]
    y = torch.as_tensor(labels, device=model.device)
    history = []
    for _ in range(plan["epochs"]):
        ids = torch.multinomial(weights, len(labels), replacement=True, generator=generators[0])
        slots = torch.randint(len(x), (len(ids),), generator=generators[1])
        losses = []
        for batch, slot in zip(ids.split(plan["batch_size"]), slots.split(plan["batch_size"]), strict=True):
            values = x[0][batch].clone()
            for key in range(1, len(x)):
                values[slot == key] = x[key][batch[slot == key]]
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(head(values), y[batch])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
    return head.eval(), history


def delta(variant, base, values, predictions):
    return {"delta_macro_f1_pp": 100 * (values[variant]["macro_f1"] - values[base]["macro_f1"]),
            **compare_cases(predictions[variant], predictions[base], "truth")}


def main():
    plan = read_json(PLAN)
    before = protected_files()
    lock, study, train_rows, original_val = development()
    destination = OUTPUT / "controlled"
    destination.mkdir(parents=True, exist_ok=False)
    report = {"plan_sha256": sha256(PLAN), "lock_sha256": sha256(lock), "seed": {}, "frozen_head": {}}
    torch.set_num_threads(4)
    model = LockedModels(study, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    valid_rows, valid_images = validation_images(original_val, plan)
    train_images = load_images(train_rows)
    source = OUTPUT / "audit"
    audit = read_json(source / "results.json")
    if audit["lock_sha256"] != sha256(lock) or audit["validation_manifest_sha256"] != sha256(BENCHMARK / "validation_manifest.csv"):
        raise ValueError("Cache embedding khác khóa hoặc manifest.")
    with np.load(source / "embeddings.npz", allow_pickle=False) as cache:
        train = {"control": cache["train"]}
        valid = {"control": cache["validation"]}
    for name in ("window", "crop", "bright", "dark"):
        train[name] = embeddings([change_image(image, name) for image in train_images], model)
        if name in ("window", "crop"):
            valid[name] = embeddings([change_image(image, name) for image in valid_images], model)
    frozen_values, frozen_cases = {}, {}
    base_logits = scores(model.head, valid["control"])
    for method in plan["aggregation"]:
        frozen_values[method], frozen_cases[method] = patient_results(valid_rows, base_logits, method)
    for size in (80, 120):
        name = f"intermediate_{size}"
        frozen_values[name], frozen_cases[name] = patient_results(valid_rows, scores(model.head, embeddings(valid_images, model, size)))
    saved = read_manifest(BENCHMARK / "EXP-02-patients.csv")
    if [r["prediction"] for r in frozen_cases["majority"]] != [r["prediction"] for r in saved]:
        raise ValueError("Đối chứng ResNet18 khác nhãn Validation đã lưu.")
    report["frozen_head"] = {"metrics": frozen_values,
                            "paired": {name: delta(name, "majority", frozen_values, frozen_cases)
                                       for name in frozen_values if name != "majority"}}

    counts = Counter(row["patient_id"] for row in train_rows)
    uniform = torch.ones(len(train_rows), dtype=torch.double)
    patient = torch.tensor([1 / counts[row["patient_id"]] for row in train_rows], dtype=torch.double)
    for seed in plan["seeds"]:
        values, cases = {}, {}
        for name in plan["head_variants"]:
            start = name if name in ("window", "crop") else "control"
            inputs = [train[start]] if name != "augmentation" else [train["control"], train["bright"], train["dark"]]
            head, losses = train_head(model, inputs, targets(train_rows), patient if name == "patient_balance" else uniform, plan, seed)
            values[name], cases[name] = patient_results(valid_rows, scores(head, valid[start]))
            path = destination / f"{name}-{seed}"
            save_checkpoint(path.with_suffix(".pt"), {"head": head.state_dict(), "seed": seed, "variant": name,
                                                       "model_lock_sha256": sha256(lock)})
            write_csv(path.with_suffix(".csv"), cases[name][0].keys(), cases[name])
            values[name] |= {"loss": losses, "head_sha256": sha256(path.with_suffix(".pt"))}
        report["seed"][str(seed)] = {"metrics": values, "paired": {name: delta(name, "control", values, cases)
                                                                  for name in values if name != "control"}}
        print(seed, {name: round(row["macro_f1"] * 100, 2) for name, row in values.items()}, flush=True)
    after = protected_files()
    if before != after:
        raise ValueError("Hiện vật Test đã khóa thay đổi.")
    write_json(destination / "results.json", report | {"tests_after": after})


if __name__ == "__main__":
    main()
