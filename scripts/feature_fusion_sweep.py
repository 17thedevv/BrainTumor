"""Chạy nhiều cấu hình Feature Fusion và lưu log riêng cho từng lượt."""

import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime

from src.common import read_json, sha256, write_csv, write_json
from src.feature_fusion import run_validation


class TrainingLog:
    def __init__(self, file, notebook_output):
        self.file = file
        self.notebook_output = notebook_output

    def write(self, text):
        self.file.write(text)
        return self.notebook_output.write(text)

    def flush(self):
        self.file.flush()
        self.notebook_output.flush()


def resolved_trials(base, plan):
    default = next(trial for trial in base["cnn_trials"] if trial["id"] == "CNN-12-BAL")
    ids = [trial["id"] for trial in plan["trials"]]
    if len(ids) != len(set(ids)) or plan["reference"] not in ids:
        raise ValueError("ID phải duy nhất và có cấu hình đối chứng.")
    for trial in plan["trials"]:
        unknown = set(trial) - {"id", "epochs", "learning_rate", "image_size", "seed"}
        trial_id = trial["id"]
        if unknown or not trial_id.startswith("FF-") or not trial_id.replace("-", "").isalnum():
            raise ValueError(f"Cấu hình thí nghiệm không hợp lệ: {trial}")
        config = {**base, **{key: trial[key] for key in ("image_size", "learning_rate", "seed") if key in trial}}
        config["cnn_trials"] = [{**default, "id": trial_id, "epochs": trial.get("epochs", default["epochs"])}]
        yield trial_id, config


def run_sweep(base_path, plan_path, manifest, output, device, *, class_weight_counts=None, class_weight_scope="both"):
    plan = read_json(plan_path)
    base = read_json(base_path)
    if class_weight_counts is not None:
        base["class_weight_counts"] = class_weight_counts
        if class_weight_scope != "both":
            base["class_weight_scope"] = class_weight_scope
    configs = list(resolved_trials(base, plan))
    output.mkdir(parents=True, exist_ok=False)
    manifest_hash = sha256(manifest)
    summary = {
        "manifest_sha256": manifest_hash, "reference": plan["reference"], "device": str(device),
        "planned_trials": [trial_id for trial_id, _ in configs], "trials": [],
    }
    write_json(output / "plan.json", dict(configs))
    write_json(output / "comparison.json", summary)
    cache = {}
    for trial_id, config in configs:
        directory = output / trial_id
        directory.mkdir()
        row = {"id": trial_id, "image_size": config["image_size"], "epochs": config["cnn_trials"][0]["epochs"],
               "learning_rate": config["learning_rate"], "seed": config["seed"], "log": f"{trial_id}/train.log"}
        with (output / row["log"]).open("x", encoding="utf-8", buffering=1) as file:
            stream = TrainingLog(file, sys.stdout)
            with redirect_stdout(stream), redirect_stderr(stream):
                print(f"{datetime.now().astimezone().isoformat()} | Bắt đầu {trial_id}")
                print(f"Cấu hình {config}")
                print(f"SHA-256 manifest {manifest_hash}", flush=True)
                try:
                    if sha256(manifest) != manifest_hash:
                        raise RuntimeError("Manifest đã thay đổi trong đợt thử.")
                    report = run_validation(config, manifest, directory / "run", device, input_cache=cache)
                    row.update(status="completed", result=f"{trial_id}/run/validation.json", seconds=report["seconds"])
                    for method, result in report["best_by_method"].items():
                        row[f"{method}_macro_f1"] = result["macro_f1"]
                    row["fusion_accuracy"] = report["best_by_method"]["fusion"]["accuracy"]
                    row["fusion_c"] = report["best_by_method"]["fusion"]["c"]
                    print(f"{datetime.now().astimezone().isoformat()} | Xong {trial_id} trong {row['seconds']:.1f} giây")
                except Exception as error:
                    print(f"{datetime.now().astimezone().isoformat()} | Lỗi {trial_id}")
                    traceback.print_exc()
                    row.update(status="failed", error=f"{type(error).__name__}: {error}")
        summary["trials"].append(row)
        write_json(output / "comparison.json", summary)
        write_csv(output / "comparison.csv", (
            "id", "status", "image_size", "epochs", "learning_rate", "seed", "texture_macro_f1", "cnn_macro_f1",
            "fusion_macro_f1", "fusion_accuracy", "fusion_c", "seconds", "log", "result", "error",
        ), summary["trials"])
    return summary
