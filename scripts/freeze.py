from pathlib import Path

from src.common import MANIFEST, METRICS, ROOT, read_json, sha256, write_json
from src.train import load_checkpoint

LOCK = METRICS / "selection.json"


def freeze():
    if LOCK.exists():
        return validate_lock()
    manifest_hash = sha256(MANIFEST)
    candidates = []
    for index in range(1, 4):
        experiment = f"EXP-0{index}"
        run = ROOT / "experiments" / experiment
        done = read_json(run / "complete.json")
        checkpoint = run / "checkpoints" / "best.pt"
        artifact = load_checkpoint(checkpoint)
        if (artifact["config"]["id"] != experiment or artifact["tiny_per_class"] is not None
                or artifact["manifest_sha256"] != manifest_hash
                or done["best_checkpoint_sha256"] != sha256(checkpoint)
                or done["best_macro_f1"] != artifact["validation"]["macro_f1"]):
            raise ValueError(f"Unexpected experiment artifact: {experiment}")
        candidates.append({
            "id": experiment,
            "config": artifact["config"],
            "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
            "checkpoint_sha256": done["best_checkpoint_sha256"],
            "best_epoch": artifact["epoch"], "validation": artifact["validation"],
        })
    selection = {
        "manifest_sha256": manifest_hash,
        "rule": "Highest validation macro F1; ties resolved by lower experiment ID.",
        "winner": max(candidates, key=lambda item: item["validation"]["macro_f1"])["id"],
        "candidates": candidates,
    }
    write_json(LOCK, selection)
    print(f"Selection frozen using validation only: {selection['winner']}")
    return selection


def validate_lock():
    selection = read_json(LOCK)
    if selection["manifest_sha256"] != sha256(MANIFEST):
        raise ValueError("The test manifest changed after model selection.")
    for candidate in selection["candidates"]:
        if sha256(ROOT / Path(candidate["checkpoint"])) != candidate["checkpoint_sha256"]:
            raise ValueError(f"Frozen checkpoint changed: {candidate['id']}")
    return selection


if __name__ == "__main__":
    freeze()
