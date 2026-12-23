"""Huấn luyện, khóa hoặc đánh giá lượt MRI mới tách theo bệnh nhân."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from itertools import product
import math
import sys
import traceback

import joblib
import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight

from scripts.audit_patient_split import audit_patient_split
from scripts.feature_fusion_sweep import TrainingLog
from scripts.prepare_patient_benchmark import MANIFEST
from scripts.review_mri_benchmark import baseline_predict, benchmark
from src.common import CLASSES, DATA, ROOT, read_json, read_manifest, sha256, write_csv, write_json
from src.data import frame, make_loader, to_tensor
from src.feature_fusion import build_encoder, load_split, texture_features, train_encoder
from src.fusion_inference import prepare_image
from src.inference import decode_image, restore_model
from src.train import load_checkpoint, save_checkpoint, train

PLAN = ROOT / "configs/patient_benchmark_v1.json"
LABELS = np.arange(len(CLASSES))
MENINGIOMA = CLASSES.index("meningioma")
OUTPUT = ROOT / "experiments/PATIENT-BENCHMARK-V1"


def verified_manifest():
    rows = read_manifest(MANIFEST)
    audit = audit_patient_split(rows)
    if not audit["complete_and_disjoint_by_supplied_id"]:
        raise ValueError("Manifest chưa đạt điều kiện tách theo mã bệnh nhân.")
    reference = read_json(ROOT / "reports/metrics/patient_benchmark_v1_audit.json")
    if sha256(MANIFEST) != reference["manifest_sha256"]:
        raise ValueError("Manifest khác bản đã kiểm tra.")
    return rows


def verify_images(rows):
    for row in rows:
        if sha256(DATA / row["path"]) != row["sha256"]:
            raise ValueError(f"Ảnh khác hash manifest: {row['path']}")


def train_cnns(plan, device, workers):
    verify_images(row for row in verified_manifest() if row["split"] in ("train", "validation"))
    for baseline in plan["baseline_ids"]:
        config = read_json(ROOT / "configs" / f"{baseline}.json")
        config.update(size=plan["baseline_image_size"], epochs=plan["baseline_epochs"],
                      patience=min(plan["baseline_epochs"], config["patience"]))
        directory = OUTPUT / baseline
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Train {baseline} | {directory / 'train.log'}", flush=True)
        with (directory / "train.log").open("a", encoding="utf-8", buffering=1) as log:
            stream = TrainingLog(log, sys.stdout)
            with redirect_stdout(stream), redirect_stderr(stream):
                try:
                    train(config, MANIFEST, directory, device, workers)
                except Exception:
                    traceback.print_exc()
                    raise


def patient_votes(rows, predictions):
    patients = {}
    for row, label in zip(rows, predictions, strict=True):
        source, truth, counts = patients.setdefault(
            row["patient_id"], (row["source"], int(row["label_id"]), np.zeros(len(CLASSES), dtype=int)),
        )
        if source != row["source"] or truth != int(row["label_id"]):
            raise ValueError("Nhãn hoặc nguồn thay đổi trong cùng một mã bệnh nhân.")
        counts[int(label)] += 1
    return [
        {"patient_id": pid, "source": source, "truth": CLASSES[truth],
         "prediction": CLASSES[int(np.argmax(counts))], "images": int(counts.sum())}
        for pid, (source, truth, counts) in sorted(patients.items())
    ]


def metrics(truth, predictions):
    return {
        "samples": len(truth), "accuracy": float(accuracy_score(truth, predictions)),
        "macro_f1": float(f1_score(truth, predictions, labels=LABELS, average="macro", zero_division=0)),
        "meningioma_f1": float(f1_score(truth, predictions, labels=LABELS, average=None, zero_division=0)[MENINGIOMA]),
        "meningioma_recall": float(recall_score(truth, predictions, labels=LABELS, average=None,
                                               zero_division=0)[MENINGIOMA]),
        "confusion_matrix": confusion_matrix(truth, predictions, labels=LABELS).tolist(),
    }


def summarize(rows, predictions):
    cases = patient_votes(rows, predictions)
    truth = [int(row["label_id"]) for row in rows]
    return {
        "image": metrics(truth, predictions),
        "patient": metrics([CLASSES.index(row["truth"]) for row in cases],
                           [CLASSES.index(row["prediction"]) for row in cases]),
    }, cases


def rank(stats):
    return stats["patient"]["macro_f1"], stats["patient"]["meningioma_recall"]


def cnn_outputs(name, rows, device, workers, embedding=False):
    path = OUTPUT / name / "checkpoints/best.pt"
    model, config, _ = restore_model(path)
    if embedding:
        if config["model"] != "resnet18":
            raise ValueError("Nhánh embedding dùng checkpoint ResNet18 của lượt này.")
        model.fc = torch.nn.Identity()
    model = model.to(device)
    loader = make_loader(rows, 32, workers, size=config["size"], cuda=device.type == "cuda")
    with torch.inference_mode():
        outputs = np.concatenate([model(images.to(device)).cpu().numpy() for images, _ in loader])
    return outputs if embedding else outputs.argmax(axis=1)


def compact_embeddings(images, encoder, device):
    tensor = torch.as_tensor(images, device=device, dtype=torch.float32).unsqueeze(1) / 255
    with torch.inference_mode():
        return np.concatenate([encoder(batch).cpu().numpy() for batch in tensor.split(64)])


def classifiers(train_x, valid_x, labels, rows, plan, texture_width=0):
    base = compute_class_weight("balanced", classes=LABELS, y=labels)
    weights = plan["cnn_block_weights"] if texture_width else [1.0]
    best, best_config, best_stats, best_guesses = None, None, None, None
    trials = []
    for c, cnn_weight, meningioma in product(plan["svm_c"], weights, plan["meningioma_weight"]):
        class_weights = dict(enumerate(float(weight) for weight in base))
        class_weights[MENINGIOMA] *= meningioma
        steps = [StandardScaler()]
        if texture_width:
            cnn_width = train_x.shape[1] - texture_width
            blocks = [
                ("texture", "passthrough", slice(0, texture_width)),
                ("cnn", "passthrough", slice(texture_width, train_x.shape[1])),
            ]
            steps.append(ColumnTransformer(blocks, transformer_weights={
                "texture": 1 / math.sqrt(texture_width), "cnn": cnn_weight / math.sqrt(cnn_width),
            }))
        steps.append(LinearSVC(C=c, class_weight=class_weights, max_iter=6000, random_state=42))
        estimator = make_pipeline(*steps).fit(train_x, labels)
        guesses = estimator.predict(valid_x)
        result, _ = summarize(rows, guesses)
        settings = {"c": c, "cnn_weight": cnn_weight, "meningioma_weight": meningioma}
        trials.append(settings | result)
        if best is None or rank(result) > rank(best_stats):
            best, best_config, best_stats, best_guesses = estimator, settings, result, guesses
    return best, best_config, best_stats, best_guesses, trials


def persist_predictions(directory, model, rows, predictions):
    stats, cases = summarize(rows, predictions)
    write_csv(directory / f"{model}-images.csv", ("path", "patient_id", "source", "label", "prediction"), (
        {key: row[key] for key in ("path", "patient_id", "source", "label")} | {"prediction": CLASSES[int(label)]}
        for row, label in zip(rows, predictions, strict=True)
    ))
    write_csv(directory / f"{model}-patients.csv", cases[0].keys(), cases)
    stats["patient_accuracy_by_source"] = {
        source: {
            "patients": len(subset),
            "accuracy": sum(row["truth"] == row["prediction"] for row in subset) / len(subset),
        }
        for source in sorted({row["source"] for row in cases})
        if (subset := [row for row in cases if row["source"] == source])
    }
    return stats


def validation_lock(plan, device, workers):
    scan = verified_manifest()
    manifest_hash = sha256(MANIFEST)
    stage = OUTPUT / "validation"
    if (OUTPUT / "lock.json").exists() or stage.exists():
        raise ValueError("Lượt Validation đã tạo, dùng artifact đã lưu.")
    baseline_files = {}
    for name in plan["baseline_ids"]:
        path = OUTPUT / name / "checkpoints/best.pt"
        complete = read_json(OUTPUT / name / "complete.json")
        checkpoint = load_checkpoint(path)
        config = checkpoint["config"]
        if (complete["manifest_sha256"] != manifest_hash or sha256(path) != complete["best_checkpoint_sha256"]
                or checkpoint["manifest_sha256"] != manifest_hash or config["id"] != name
                or config["size"] != plan["baseline_image_size"] or config["epochs"] != plan["baseline_epochs"]):
            raise ValueError(f"Checkpoint khác lượt đã hoàn tất: {name}")
        baseline_files[name] = path
    train_rows = [row for row in scan if row["split"] == "train"]
    valid_rows = [row for row in scan if row["split"] == "validation"]
    verify_images((*train_rows, *valid_rows))
    stage.mkdir(parents=True)
    size = plan["fusion_image_size"]
    train_imgs, labels = load_split(train_rows, size)
    valid_imgs, valid_labels = load_split(valid_rows, size)
    texture_train, texture_valid = texture_features(train_imgs), texture_features(valid_imgs)
    res_train = cnn_outputs("EXP-02", train_rows, device, workers, embedding=True)
    res_valid = cnn_outputs("EXP-02", valid_rows, device, workers, embedding=True)
    config = {"seed": plan["fusion_seed"], "image_size": size, "batch_size": 64, "learning_rate": 0.002}
    trial = {"id": "FF-PATIENT-COMPACT", "epochs": plan["compact_encoder_epochs"], "class_balanced": True}
    encoder, history = train_encoder(
        torch.as_tensor(train_imgs, device=device).float().unsqueeze(1) / 255,
        torch.as_tensor(labels, device=device),
        torch.as_tensor(valid_imgs, device=device).float().unsqueeze(1) / 255,
        torch.as_tensor(valid_labels, device=device), config, trial,
    )
    encoder = encoder[0].eval()
    encoder_path = stage / "compact_encoder.pt"
    save_checkpoint(encoder_path, {"encoder": encoder.state_dict(), "manifest_sha256": manifest_hash, "size": size})
    write_json(stage / "compact_training.json", history)
    small_train = compact_embeddings(train_imgs, encoder, device)
    small_valid = compact_embeddings(valid_imgs, encoder, device)
    width = texture_train.shape[1]
    models = {
        "HOG-GLCM": (texture_train, texture_valid, "texture", 0),
        "CNN-RESNET-SVM": (res_train, res_valid, "resnet", 0),
        "CNN-COMPACT-SVM": (small_train, small_valid, "compact", 0),
        "FF-RESNET": (np.column_stack((texture_train, res_train)), np.column_stack((texture_valid, res_valid)), "resnet", width),
        "FF-COMPACT": (np.column_stack((texture_train, small_train)), np.column_stack((texture_valid, small_valid)), "compact", width),
    }
    outcomes = {}
    for name, path in baseline_files.items():
        predictions = cnn_outputs(name, valid_rows, device, workers)
        outcomes[name] = {"kind": "cnn", "model": path.relative_to(OUTPUT).as_posix(),
                          "validation": persist_predictions(stage, name, valid_rows, predictions)}
    for name, (train_x, valid_x, features, texture_width) in models.items():
        pipeline, settings, _, predictions, trials = classifiers(train_x, valid_x, labels, valid_rows, plan, texture_width)
        path = stage / f"{name}.joblib"
        joblib.dump(pipeline, path)
        if not np.array_equal(joblib.load(path).predict(valid_x), predictions):
            raise ValueError(f"Checkpoint không tái tạo nhãn Validation: {name}")
        outcomes[name] = {"kind": "svm", "model": path.relative_to(OUTPUT).as_posix(), "features": features,
                          "include_texture": bool(texture_width), "settings": settings,
                          "validation": persist_predictions(stage, name, valid_rows, predictions)}
        write_json(stage / f"{name}-grid.json", trials)
        print(f"{name} | {settings} | Validation patient Macro F1 {outcomes[name]['validation']['patient']['macro_f1']:.4%}", flush=True)
    def selection_key(name):
        f1, recall = rank(outcomes[name]["validation"])
        return -f1, -recall, name

    winner = min(outcomes, key=selection_key)
    fusion_winner = min((name for name in outcomes if name.startswith("FF-")), key=selection_key)
    checksums = {record["model"]: sha256(OUTPUT / record["model"]) for record in outcomes.values()}
    checksums[encoder_path.relative_to(OUTPUT).as_posix()] = sha256(encoder_path)
    write_json(OUTPUT / "lock.json", {
        "plan_sha256": sha256(PLAN), "manifest_sha256": manifest_hash, "rules": plan["rules"],
        "winner": winner, "fusion_winner": fusion_winner, "selected": outcomes, "sha256": checksums,
    })
    print(f"Đã khóa {winner} theo Validation bệnh nhân.", flush=True)


def verified_lock():
    lock_path = OUTPUT / "lock.json"
    lock = read_json(lock_path)
    rows = verified_manifest()
    if lock["plan_sha256"] != sha256(PLAN) or lock["manifest_sha256"] != sha256(MANIFEST):
        raise ValueError("Kế hoạch hoặc manifest đã thay đổi.")
    for path, checksum in lock["sha256"].items():
        if sha256(OUTPUT / path) != checksum:
            raise ValueError(f"Checkpoint đổi sau khi khóa: {path}")
    return lock_path, lock, rows


def evaluate_test(plan, device, workers):
    lock_path, lock, rows = verified_lock()
    rows = [row for row in rows if row["split"] == "test"]
    verify_images(rows)
    output = OUTPUT / "test"
    output.mkdir(parents=True, exist_ok=False)
    size = plan["fusion_image_size"]
    images, _ = load_split(rows, size)
    inputs = {"texture": texture_features(images), "resnet": cnn_outputs("EXP-02", rows, device, workers, embedding=True)}
    encoder = build_encoder(size).to(device).eval()
    encoder.load_state_dict(load_checkpoint(OUTPUT / "validation/compact_encoder.pt")["encoder"])
    inputs["compact"] = compact_embeddings(images, encoder, device)
    report = {}
    checksum = sha256(lock_path)
    for name, record in lock["selected"].items():
        if record["kind"] == "cnn":
            predictions = cnn_outputs(name, rows, device, workers)
        else:
            features = inputs[record["features"]]
            if record["include_texture"]:
                features = np.column_stack((inputs["texture"], features))
            predictions = joblib.load(OUTPUT / record["model"]).predict(features)
        report[name] = persist_predictions(output, name, rows, predictions)
        print(f"{name} | Test patient Macro F1 {report[name]['patient']['macro_f1']:.4%}", flush=True)
        write_json(output / "progress.json", {"lock_sha256": checksum, "test": report})
    write_json(output / "summary.json", {"lock_sha256": checksum, "test": report})


def predict_svm_payload(payload, svm, size, features, include_texture, compact, resnet, resnet_size):
    image = decode_image(payload)
    blocks = []
    if include_texture or features in ("texture", "compact"):
        gray = prepare_image(image, size)
    if include_texture or features == "texture":
        blocks.append(texture_features(gray[None]))
    if features == "compact":
        blocks.append(compact_embeddings(gray[None], compact, "cpu"))
    elif features == "resnet":
        blocks.append(resnet(to_tensor(frame(image, resnet_size)).unsqueeze(0)).numpy())
    return CLASSES[int(svm.predict(np.column_stack(blocks))[0])]


def measure_cpu(plan, device, workers):
    lock_path, lock, rows = verified_lock()
    validation = [row for row in rows if row["split"] == "validation"]
    compact = build_encoder(plan["fusion_image_size"]).eval()
    compact.load_state_dict(load_checkpoint(OUTPUT / "validation/compact_encoder.pt")["encoder"])
    resnet, res_config, _ = restore_model(OUTPUT / "EXP-02/checkpoints/best.pt")
    resnet.fc = torch.nn.Identity()
    selected = ("EXP-02", "FF-RESNET", "FF-COMPACT", "CNN-RESNET-SVM", "HOG-GLCM")
    predictors = {}
    expected = {}
    for name in selected:
        record = lock["selected"][name]
        path = OUTPUT / record["model"]
        if record["kind"] == "cnn":
            model, config, _ = restore_model(path)
            predictors[name] = partial(baseline_predict, model=model, size=config["size"])
        else:
            predictors[name] = partial(
                predict_svm_payload, svm=joblib.load(path), size=plan["fusion_image_size"],
                features=record["features"], include_texture=record["include_texture"],
                compact=compact, resnet=resnet, resnet_size=res_config["size"],
            )
        saved = read_manifest(OUTPUT / "validation" / f"{name}-images.csv")
        expected[name] = {row["path"]: row["prediction"] for row in saved}
    result = benchmark(validation, predictors, expected)
    write_json(OUTPUT / "cpu_validation.json", {"lock_sha256": sha256(lock_path), **result})
    for name in selected:
        print(f"{name} | CPU p50 {result['timings_ms'][name]['p50']:.2f} ms", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "lock", "test", "cpu"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run = {"train": train_cnns, "lock": validation_lock, "test": evaluate_test, "cpu": measure_cpu}[args.stage]
    run(read_json(PLAN), torch.device(args.device), args.workers)


if __name__ == "__main__":
    main()
