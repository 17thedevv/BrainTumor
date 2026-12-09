import torch

import src.train
from src.common import read_json


def test_cuda_oom_retries_with_smaller_batch(monkeypatch, tmp_path):
    attempts = []

    def fake_train_run(config, manifest, output, device, workers, batch, tiny, stop_after):
        attempts.append(batch)
        if len(attempts) < 3:
            raise torch.cuda.OutOfMemoryError("simulated")
        return [{"epoch": 1, "batch_size": batch}]

    monkeypatch.setattr(src.train, "train_run", fake_train_run)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    result = src.train.train(
        {"batch_size": 16}, tmp_path / "manifest.csv", tmp_path, torch.device("cuda"), workers=2,
    )
    assert attempts == [16, 8, 4]
    assert result == [{"epoch": 1, "batch_size": 4}]
    assert [incident["retry_batch_size"] for incident in read_json(tmp_path / "oom.json")] == [8, 4]
