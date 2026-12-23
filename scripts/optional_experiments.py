import argparse
import subprocess
import sys

from scripts.freeze import validate_lock
from src.common import METRICS, ROOT, read_json, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    lock = validate_lock()
    baselines = {row["id"]: row for row in lock["candidates"]}
    planned = [
        ("AUG-OFF", "EXP-02", {"augment": False}),
        ("BACKBONE-FROZEN", "EXP-02", {"fine_tune": False}),
        ("SEED-43", lock["winner"], {"seed": 43}),
    ]
    results = []
    for name, baseline_id, overrides in planned:
        baseline = baselines[baseline_id]
        config = baseline["config"] | {"id": name} | overrides
        output = ROOT / "experiments" / name
        cfg_file = output / "config.json"
        write_json(cfg_file, config)
        print(f"Starting or resuming {name} | {output / 'train.log'}", flush=True)
        with (output / "train.log").open("a", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, "-X", "utf8", "-u", "-m", "src.train", str(cfg_file),
                 "--device", args.device, "--workers", str(args.workers)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        done = read_json(output / "complete.json")
        history = read_json(output / "history.json")
        best = max(history, key=lambda row: row["validation"]["macro_f1"])
        if done["manifest_sha256"] != lock["manifest_sha256"]:
            raise ValueError(f"Manifest changed for {name}")
        results.append({
            "variant": name, "baseline": baseline_id, "overrides": overrides,
            "best_epoch": best["epoch"], "epochs": done["epochs"],
            "validation": best["validation"], "baseline_validation": baseline["validation"],
            "delta_macro_f1": best["validation"]["macro_f1"] - baseline["validation"]["macro_f1"],
            "training_seconds": done["total_epoch_seconds"],
        })
        write_json(METRICS / "optional_validation.json", {
            "manifest_sha256": lock["manifest_sha256"], "results": results,
        })


if __name__ == "__main__":
    main()
