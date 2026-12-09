import csv

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix, f1_score

from scripts.freeze import validate_lock
from src.common import CLASSES, METRICS, read_json, read_manifest

pytestmark = pytest.mark.skipif(
    not (METRICS / "comparison.json").exists(), reason="Full test evaluation not yet run",
)


def test_locked_evaluation_matches_manifest_and_predictions():
    selection = validate_lock()
    comparison = read_json(METRICS / "comparison.json")
    assert selection["manifest_sha256"] == comparison["manifest_sha256"]
    assert selection["winner"] == comparison["winner_from_validation"]
    assert selection["winner"] == max(
        selection["candidates"], key=lambda row: row["validation"]["macro_f1"],
    )["id"]
    test = read_manifest(split="test")
    for result in comparison["models"]:
        with (METRICS / f"{result['experiment']}_predictions.csv").open(
            newline="", encoding="utf-8",
        ) as source:
            rows = list(csv.DictReader(source))
        assert [row["path"] for row in rows] == [item["path"] for item in test]
        truth = [row["truth"] for row in rows]
        assert truth == [item["label"] for item in test]
        probability = np.asarray([[float(row[f"p_{label}"]) for label in CLASSES] for row in rows])
        assert np.allclose(probability.sum(axis=1), 1.0)
        prediction = [row["prediction"] for row in rows]
        assert prediction == [CLASSES[i] for i in probability.argmax(axis=1)]
        assert result["accuracy"] == pytest.approx(np.mean(np.asarray(prediction) == truth))
        assert result["macro_f1"] == pytest.approx(f1_score(truth, prediction, labels=CLASSES, average="macro"))
        assert result["confusion_matrix"] == confusion_matrix(truth, prediction, labels=CLASSES).tolist()
