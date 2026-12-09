import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageOps

from src.common import CLASSES, DATA, FIGURES, SEED, read_manifest, sample_rows
from src.data import augmentation, frame, make_loader


def main():
    torch.manual_seed(SEED)
    rows = read_manifest(split="train")
    figure, axes = plt.subplots(3, 4, figsize=(10, 7), layout="constrained")
    for column, row in enumerate(sample_rows(rows, 1)):
        with Image.open(DATA / row["path"]) as source:
            original = ImageOps.exif_transpose(source).convert("RGB")
        resized = frame(original)
        for axis, image in zip(axes[:, column], (original, resized, augmentation()(resized)), strict=True):
            axis.imshow(image)
            axis.set_xticks([])
            axis.set_yticks([])
        axes[0, column].set_title(CLASSES[column])
    for axis, label in zip(axes[:, 0], ("Ảnh gốc", "224 × 224", "Augmentation train"), strict=True):
        axis.set_ylabel(label)
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / "preprocessing.png", dpi=150)
    images, targets = next(iter(make_loader(rows, 8, workers=2, train=True, augment=True)))
    assert images.shape == (8, 3, 224, 224)
    print(f"Batch {tuple(images.shape)}, targets {targets.tolist()}")


if __name__ == "__main__":
    main()
