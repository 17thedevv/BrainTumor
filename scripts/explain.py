import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageOps

from scripts.freeze import validate_lock
from src.common import CLASSES, DATA, FIGURES, METRICS, ROOT, write_json
from src.inference import Predictor


def main():
    selection = validate_lock()
    winner = selection["winner"]
    artifact = next(item for item in selection["candidates"] if item["id"] == winner)
    torch.set_num_threads(4)
    predictor = Predictor(ROOT / artifact["checkpoint"])
    with (METRICS / f"{winner}_predictions.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    chosen = []
    for correct in (True, False):
        candidates = [row for row in rows if (row["truth"] == row["prediction"]) == correct]
        chosen.extend(max(group, key=lambda row: float(row[f"p_{row['prediction']}"]))
                      for label in CLASSES if (group := [row for row in candidates if row["truth"] == label]))
    if not chosen:
        raise ValueError("No examples are available.")
    figure, axes = plt.subplots(len(chosen), 3, figsize=(9, 2.6 * len(chosen)), squeeze=False)
    output = []
    for index, row in enumerate(chosen):
        with Image.open(DATA / row["path"]) as source:
            original = ImageOps.exif_transpose(source).convert("RGB")
        result = predictor.predict(original)
        prediction = CLASSES[result["prediction"]]
        confidence = float(result["probabilities"][result["prediction"]])
        for axis, data, title in zip(
            axes[index], (original, result["heatmap"], result["overlay"]),
            ("MRI gốc", "Grad-CAM", "Chồng trên ảnh đã định khung"), strict=True,
        ):
            axis.imshow(data, cmap="turbo", vmin=0, vmax=1)
            axis.axis("off")
            if index == 0:
                axis.set_title(title)
        axes[index, 0].text(
            0.5, -0.04, f'{row["truth"]} → {prediction} · {confidence:.1%}',
            ha="center", va="top", transform=axes[index, 0].transAxes, fontsize=9,
        )
        output.append({"path": row["path"], "truth": row["truth"], "prediction": prediction,
                       "softmax": confidence, "correct": row["truth"] == prediction,
                       "cam_max": float(result["heatmap"].max())})
    figure.tight_layout()
    figure.savefig(FIGURES / "gradcam_examples.png", dpi=145)
    plt.close(figure)
    write_json(METRICS / "gradcam.json", {"experiment": winner, "device": "cpu", "examples": output})


if __name__ == "__main__":
    main()
