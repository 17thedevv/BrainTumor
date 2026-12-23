import gc

import torch

from src.common import CLASSES, MANIFEST, METRICS, ROOT, read_json, read_manifest, sample_rows, sha256, write_json
from src.data import make_loader
from src.models import build_model, training_mode
from src.train import load_checkpoint, optimize, seed_all, train


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(42)
    rows = sample_rows(read_manifest(split="train"), 2)
    images, target = next(iter(make_loader(rows, 8)))
    assert images.shape == (8, 3, 224, 224)
    assert sorted(set(target.tolist())) == list(range(len(CLASSES)))
    results = {}
    for index in range(1, 4):
        config = read_json(ROOT / "configs" / f"EXP-0{index}.json")
        name = config["model"]
        model = build_model(name, pretrained=config["pretrained"]).to(device, memory_format=torch.channels_last)
        optimizer = optimize(model, config)
        training_mode(model, name)
        logits = model(images.to(device, memory_format=torch.channels_last))
        assert logits.shape == (8, 4) and torch.isfinite(logits).all()
        loss = torch.nn.functional.cross_entropy(logits, target.to(device))
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
        assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
        optimizer.step()
        results[name] = {"forward_shape": list(logits.shape), "backward_loss": loss.item()}
        print(f"{name} forward/backward: {loss.item():.4f}", flush=True)
        del model, optimizer, logits, loss, gradients
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    config = read_json(ROOT / "configs" / "EXP-01.json") | {
        "id": "SMOKE", "epochs": 30, "patience": 30, "lr": 0.003, "seed": 42,
        "batch_size": 8, "effective_batch_size": 8,
    }
    output = ROOT / "experiments" / f"SMOKE-{sha256(MANIFEST)[:12]}"
    train(config, MANIFEST, output, device, workers=0, tiny=4, stop_after=2)
    first = load_checkpoint(output / "checkpoints" / "last.pt")
    assert first["epoch"] >= 2
    history = train(config, MANIFEST, output, device, workers=0, tiny=4, stop_after=24)
    assert len(history) == 24 and history[:2] == first["history"][:2]
    best = load_checkpoint(output / "checkpoints" / "best.pt")
    model = build_model(config["model"])
    model.load_state_dict(best["model"])
    assert best["validation"]["accuracy"] >= 0.90, best["validation"]
    assert history[-1]["train"]["loss"] < history[0]["train"]["loss"]
    write_json(METRICS / "smoke.json", {
        "models": results, "device": str(device), "train_images": 16,
        "manifest_sha256": sha256(MANIFEST),
        "resume_boundary_epoch": 2, "final_epoch": len(history),
        "first_training_loss": history[0]["train"]["loss"],
        "last_training_loss": history[-1]["train"]["loss"],
        "best_accuracy_on_same_16_images": best["validation"]["accuracy"],
        "best_checkpoint_loaded": True,
    })


if __name__ == "__main__":
    main()
