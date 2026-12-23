import argparse
import subprocess
import sys

from scripts.freeze import validate_lock
from src.common import METRICS, ROOT, read_json, sha256, write_json


def run_trial(trial, baseline, manifest_hash, device, workers):
    name = trial["id"]
    overrides = trial["overrides"]
    config = baseline["config"] | overrides | {"id": name}
    directory = ROOT / "experiments" / name
    config_path = directory / "config.json"
    checkpoint = directory / "checkpoints" / "best.pt"
    complete = directory / "complete.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError(f"Cấu hình đã lưu khác kế hoạch: {name}")
    write_json(config_path, config)

    if not complete.exists():
        log_path = directory / "train.log"
        print(f"{name}: {log_path}", flush=True)
        with log_path.open("a", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, "-X", "utf8", "-u", "-m", "src.train", str(config_path),
                 "--device", device, "--workers", str(workers)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
            )

    run = read_json(directory / "run.json")
    summary = read_json(complete)
    history = read_json(directory / "history.json")
    best = max(history, key=lambda row: row["validation"]["macro_f1"])
    if (run["config"] != config or run["tiny_per_class"] is not None
            or summary["manifest_sha256"] != manifest_hash
            or summary["best_checkpoint_sha256"] != sha256(checkpoint)
            or summary["best_macro_f1"] != best["validation"]["macro_f1"]):
        raise ValueError(f"Không xác thực được kết quả: {name}")
    delta = best["validation"]["macro_f1"] - baseline["validation"]["macro_f1"]
    print(f"{name}: macro F1 {best['validation']['macro_f1']:.4f} | delta {delta:+.4f}", flush=True)
    return {
        **trial, "config": config, "epochs": summary["epochs"], "best_epoch": best["epoch"],
        "validation": best["validation"], "baseline_validation": baseline["validation"],
        "delta_macro_f1": delta, "best_checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "best_checkpoint_sha256": summary["best_checkpoint_sha256"], "batch_used": best["batch_size"],
        "training_seconds": summary["total_epoch_seconds"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    plan_path = ROOT / "configs" / "tuning.json"
    plan = read_json(plan_path)
    baseline_lock = validate_lock()
    manifest_hash = baseline_lock["manifest_sha256"]
    baselines = {row["id"]: row for row in baseline_lock["candidates"]}
    trials = plan["trials"]
    result_path = METRICS / "hyperparameter_tuning.json"
    header = {"manifest_sha256": manifest_hash, "plan_sha256": sha256(plan_path), "planned_trials": len(trials)}
    if result_path.exists():
        previous = read_json(result_path)
        if any(previous[key] != value for key, value in header.items()):
            raise ValueError("Kế hoạch hoặc manifest đã đổi so với lần chạy trước.")

    results = []
    for trial in trials:
        result = run_trial(trial, baselines[trial["baseline"]], manifest_hash, args.device, args.workers)
        results.append(result)
        report = header | {"trials": results}
        if len(results) == len(trials):
            best_by_model = {}
            for baseline_id, baseline in baselines.items():
                choices = [baseline, *(item for item in results if item["baseline"] == baseline_id)]
                best = max(choices, key=lambda row: row["validation"]["macro_f1"])
                best_by_model[baseline_id] = {"id": best["id"], "validation": best["validation"]}
            report["best_by_model"] = best_by_model
        write_json(result_path, report)


if __name__ == "__main__":
    main()
