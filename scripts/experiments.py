import argparse
import subprocess
import sys

from src.common import MANIFEST, METRICS, ROOT, read_json, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    smoke = METRICS / "smoke.json"
    if not smoke.exists() or read_json(smoke).get("manifest_sha256") != sha256(MANIFEST):
        raise SystemExit("Run scripts.smoke successfully before full training.")
    for index in range(1, 4):
        experiment = f"EXP-0{index}"
        config = ROOT / "configs" / f"{experiment}.json"
        directory = ROOT / "experiments" / experiment
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Starting or resuming {experiment} | {directory / 'train.log'}", flush=True)
        with (directory / "train.log").open("a", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, "-X", "utf8", "-u", "-m", "src.train", str(config),
                 "--device", args.device, "--workers", str(args.workers)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
            )


if __name__ == "__main__":
    main()
