import argparse
import gc
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.common import CLASSES, MANIFEST, ROOT, read_json, read_manifest, sample_rows, sha256, write_json
from src.data import IMAGE_SIZE, make_loader
from src.models import build_model, trainable_layers, training_mode

FORMAT = 1


def save_checkpoint(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(min(4, os.cpu_count() or 1))


def scores(truth, prediction):
    matrix = np.bincount(4 * truth + prediction, minlength=16).reshape(4, 4)
    correct = matrix.diagonal()
    totals = matrix.sum(1) + matrix.sum(0)
    f1 = np.divide(2 * correct, totals, out=np.zeros(4), where=totals > 0)
    return {"accuracy": float(correct.sum() / matrix.sum()), "macro_f1": float(f1.mean())}


def epoch_pass(model, name, loader, device, amp=False, optimizer=None, scaler=None, accumulation=1, fine_tune=True):
    training = optimizer is not None
    if training:
        training_mode(model, name, fine_tune)
        optimizer.zero_grad(set_to_none=True)
    else:
        model.eval()
    targets = []
    predictions = []
    loss_sum = torch.zeros((), device=device)
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    accumulated_images = 0
    target_images = loader.batch_size * accumulation
    with torch.set_grad_enabled(training):
        for index, (images, truth) in enumerate(loader):
            images = images.to(device, non_blocking=amp, memory_format=torch.channels_last)
            truth = truth.to(device, non_blocking=amp)
            with torch.autocast(device_type=device.type, enabled=amp, dtype=torch.float16):
                logits = model(images)
                loss = loss_fn(logits, truth)
            if training:
                scaler.scale(loss / target_images).backward()
                accumulated_images += len(truth)
                if (index + 1) % accumulation == 0 or index + 1 == len(loader):
                    scaler.unscale_(optimizer)
                    if accumulated_images != target_images:
                        for group in optimizer.param_groups:
                            for parameter in group["params"]:
                                if parameter.grad is not None:
                                    parameter.grad.mul_(target_images / accumulated_images)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    accumulated_images = 0
            loss_sum += loss.detach()
            targets.append(truth)
            predictions.append(logits.detach().argmax(dim=1))
    truth = torch.cat(targets).cpu().numpy()
    prediction = torch.cat(predictions).cpu().numpy()
    return {"loss": float(loss_sum.item() / len(truth)), **scores(truth, prediction)}


def optimize(model, config):
    backbone, head = trainable_layers(model, config["model"])
    if backbone:
        model.requires_grad_(False)
        head.requires_grad_(True)
    groups = [{"params": head.parameters(), "lr": config["lr"]}]
    if backbone and config.get("fine_tune", True):
        params = []
        for layer in backbone:
            layer.requires_grad_(True)
            params.extend(layer.parameters())
        groups.append({"params": params, "lr": config["backbone_lr"]})
    return torch.optim.AdamW(groups, weight_decay=config["weight_decay"])


def train_run(config, manifest, output, device, workers, batch, tiny=None, stop_after=None):
    seed_all(config["seed"])
    checkpoint_dir = output / "checkpoints"
    last_path = checkpoint_dir / "last.pt"
    best_path = checkpoint_dir / "best.pt"
    manifest_hash = sha256(manifest)
    latest = load_checkpoint(last_path) if last_path.exists() else None
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / "manifest.csv"
    if snapshot.exists() and sha256(snapshot) != manifest_hash:
        raise ValueError("The experiment already uses another manifest.")
    if not snapshot.exists():
        snapshot.write_bytes(Path(manifest).read_bytes())
    if latest and (latest["config"] != config or latest["manifest_sha256"] != manifest_hash
                   or latest["tiny_per_class"] != tiny):
        raise ValueError("The checkpoint configuration or manifest does not match the current run.")

    train_rows = read_manifest(manifest, "train")
    val_rows = read_manifest(manifest, "validation")
    if tiny is not None:
        train_rows = sample_rows(train_rows, tiny, config["seed"])
        val_rows = train_rows
        write_json(output / "tiny_paths.json", [row["path"] for row in train_rows])
    if not train_rows or not val_rows:
        raise ValueError("Both train and validation need examples.")

    amp = device.type == "cuda"
    model_name = config["model"]
    model = build_model(model_name, pretrained=config["pretrained"] and latest is None)
    model.to(device, memory_format=torch.channels_last)
    optimizer = optimize(model, config)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    history = []
    best = -1.0
    no_progress = 0
    if latest:
        model.load_state_dict(latest["model"])
        optimizer.load_state_dict(latest["optimizer"])
        scheduler.load_state_dict(latest["scheduler"])
        if amp and latest["scaler"]:
            scaler.load_state_dict(latest["scaler"])
        torch.set_rng_state(latest["rng"])
        if amp and latest["cuda_rng"] is not None:
            torch.cuda.set_rng_state(latest["cuda_rng"])
        history, best, no_progress = latest["history"], latest["best"], latest["no_progress"]
        del latest
    accumulation = math.ceil(config["effective_batch_size"] / batch)
    train_loader = make_loader(
        train_rows, batch, workers, train=True, augment=config["augment"] and tiny is None,
        cuda=amp, seed=config["seed"], size=config["size"],
    )
    val_loader = make_loader(val_rows, batch, workers, cuda=amp, size=config["size"])
    write_json(output / "run.json", {
        "config": config, "manifest_sha256": manifest_hash, "tiny_per_class": tiny,
        "hardware": {"device": str(device), "platform": platform.platform(), "cpu": platform.processor(),
                     "gpu": torch.cuda.get_device_name(device) if amp else None,
                     "cuda": torch.version.cuda, "torch": str(torch.__version__)},
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
    })
    epochs = min(config["epochs"], stop_after) if stop_after is not None else config["epochs"]
    for epoch in range(len(history) + 1, epochs + 1):
        if no_progress >= config["patience"]:
            break
        start = time.perf_counter()
        if amp:
            torch.cuda.reset_peak_memory_stats(device)
        train_loader.sampler.epoch = epoch
        learning_rates = [group["lr"] for group in optimizer.param_groups]
        train_metrics = epoch_pass(
            model, model_name, train_loader, device, amp, optimizer, scaler, accumulation,
            fine_tune=config.get("fine_tune", True),
        )
        validation = epoch_pass(model, model_name, val_loader, device, amp)
        if not math.isfinite(train_metrics["loss"]) or not math.isfinite(validation["loss"]):
            raise ValueError("Non-finite loss.")
        metric = validation["macro_f1"]
        scheduler.step(metric)
        history.append({
            "epoch": epoch, "train": train_metrics, "validation": validation,
            "seconds": time.perf_counter() - start, "learning_rates": learning_rates,
            "batch_size": batch, "accumulation": accumulation, "amp": amp,
            "peak_vram_mib": torch.cuda.max_memory_allocated(device) / 2**20 if amp else None,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20 if amp else None,
        })
        artifact = {
            "format": FORMAT, "config": config, "manifest_sha256": manifest_hash,
            "classes": list(CLASSES), "model": model.state_dict(), "epoch": epoch,
            "tiny_per_class": tiny, "validation": validation,
        }
        if metric > best:
            best = metric
            no_progress = 0
            save_checkpoint(best_path, artifact)
        else:
            no_progress += 1
        save_checkpoint(last_path, artifact | {
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "scheduler": scheduler.state_dict(), "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if amp else None,
            "history": history, "best": best, "no_progress": no_progress,
        })
        write_json(output / "history.json", history)
        print(
            f"{config['id']} epoch {epoch:02d}/{config['epochs']} | "
            f"train loss {train_metrics['loss']:.4f} | val loss {validation['loss']:.4f} | "
            f"val macro F1 {metric:.4f} | {history[-1]['seconds']:.1f}s",
            flush=True,
        )
    if len(history) >= config["epochs"] or no_progress >= config["patience"]:
        write_json(output / "complete.json", {
            "epochs": len(history), "best_macro_f1": best, "best_checkpoint_sha256": sha256(best_path),
            "manifest_sha256": manifest_hash, "total_epoch_seconds": sum(row["seconds"] for row in history),
        })
    return history


def train(config, manifest, output, device, workers, tiny=None, stop_after=None):
    batch = config["batch_size"]
    oom_log = output / "oom.json"
    last_path = output / "checkpoints" / "last.pt"
    if last_path.exists():
        batch = load_checkpoint(last_path)["history"][-1]["batch_size"]
    incidents = read_json(oom_log) if oom_log.exists() else []
    if incidents:
        batch = min(batch, incidents[-1]["retry_batch_size"])
    while True:
        try:
            return train_run(config, manifest, output, device, workers, batch, tiny, stop_after)
        except torch.cuda.OutOfMemoryError as error:
            if batch <= 2 or device.type != "cuda":
                raise
            retry_batch = max(2, batch // 2)
            incidents.append({"batch_size": batch, "retry_batch_size": retry_batch, "error": str(error)})
            write_json(oom_log, incidents)
            print(f"CUDA OOM at batch {batch}; retrying from last saved epoch with batch {retry_batch}.", flush=True)
            batch = retry_batch
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    config = read_json(args.config)
    if config["size"] != IMAGE_SIZE:
        raise ValueError("The main protocol expects 224-pixel frames.")
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    train(config, args.manifest, args.output or ROOT / "experiments" / config["id"],
          torch.device(device_name), args.workers, stop_after=args.stop_after)


if __name__ == "__main__":
    main()
