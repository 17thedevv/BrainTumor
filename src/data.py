import random

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms as T

from src.common import CLASSES, DATA, SEED

IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def frame(image, size=IMAGE_SIZE):
    image = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.pad(image, (size, size), Image.Resampling.BILINEAR, color=(0, 0, 0))


def augmentation():
    return T.Compose([
        T.RandomAffine(8, translate=(0.035, 0.035), interpolation=T.InterpolationMode.BILINEAR),
        T.ColorJitter(brightness=0.08, contrast=0.08),
    ])


def to_tensor(image):
    return T.functional.normalize(T.functional.to_tensor(image), MEAN, STD)


class EpochSampler(Sampler):
    def __init__(self, length, seed):
        self.length = length
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        return iter((index, self.epoch) for index in torch.randperm(self.length, generator=generator).tolist())

    def __len__(self):
        return self.length


class MRIImages(Dataset):
    def __init__(self, rows, root=DATA, augment=False, size=IMAGE_SIZE, seed=SEED):
        self.rows = rows
        self.root = root
        self.size = size
        self.seed = seed
        self.augment = augmentation() if augment else None
        for row in rows:
            if CLASSES[int(row["label_id"])] != row["label"]:
                raise ValueError(f"Nhãn không nhất quán: {row['path']}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        index, epoch = index if isinstance(index, tuple) else (index, 0)
        row = self.rows[index]
        with Image.open(self.root / row["path"]) as source:
            image = frame(source, self.size)
        if self.augment is not None:
            # A per-image seed makes augmentation independent of worker assignment and resume.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.seed + epoch * len(self.rows) + index)
                image = self.augment(image)
        return to_tensor(image), int(row["label_id"])


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)


def make_loader(rows, batch, workers=0, train=False, augment=False, cuda=False, seed=SEED, size=IMAGE_SIZE):
    dataset = MRIImages(rows, augment=augment, size=size, seed=seed)
    return DataLoader(
        dataset,
        batch_size=batch,
        sampler=EpochSampler(len(dataset), seed) if train else None,
        num_workers=workers,
        generator=torch.Generator().manual_seed(seed),
        worker_init_fn=seed_worker,
        pin_memory=cuda,
        persistent_workers=workers > 0,
    )
