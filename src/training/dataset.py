"""Datasets, augmentations, and class-weight helpers for FaceHandVision training."""

from __future__ import annotations

import src.common.env_setup  # noqa: F401

import csv
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.common.config import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE


def build_transforms(split: str, polish: bool = False) -> transforms.Compose:
    if split == "train" and not polish:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(IMG_SIZE, scale=(0.82, 1.0), ratio=(0.88, 1.14)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                transforms.RandomErasing(p=0.20, scale=(0.02, 0.14), ratio=(0.3, 3.3)),
            ]
        )
    if split == "train" and polish:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(IMG_SIZE, scale=(0.90, 1.0), ratio=(0.94, 1.06)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=8),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class CSVVisionDataset(Dataset):
    """Lightweight image dataset backed by a CSV containing `rel_path,label[,sample_weight]`."""

    def __init__(
        self,
        root_dir: Path,
        csv_path: Path,
        transform: Callable | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.csv_path = Path(csv_path)
        self.transform = transform
        self.items: list[tuple[str, int, float]] = []
        with self.csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                w = float(row.get("sample_weight") or 1.0)
                self.items.append((row["rel_path"], int(row["label"]), w))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        rel_path, label, weight = self.items[idx]
        img_path = self.root_dir / rel_path
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                tensor = self.transform(img)
            else:
                tensor = transforms.ToTensor()(img)
        return tensor, label, torch.tensor(weight, dtype=torch.float32)

    def get_labels(self) -> np.ndarray:
        return np.array([it[1] for it in self.items], dtype=np.int64)


def compute_class_weights(labels: np.ndarray, num_classes: int, clamp_range: tuple[float, float] = (0.6, 2.5)) -> torch.Tensor:
    """Mild inverse-sqrt class weights normalized to mean ~1.0 for balanced recall."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw = np.sqrt(counts.mean() / counts)
    raw = np.clip(raw, clamp_range[0], clamp_range[1])
    raw = raw / raw.mean()
    return torch.tensor(raw, dtype=torch.float32)


class LandmarkDataset(Dataset):
    """Dataset of 91-D normalized hand landmark vectors with optional flip & jitter augmentation."""

    def __init__(
        self,
        npz_path: Path,
        augment: bool = False,
    ) -> None:
        data = np.load(npz_path)
        self.features = data["features"].astype(np.float32)
        self.flipped = data["flipped_features"].astype(np.float32)
        self.labels = data["labels"].astype(np.int64)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        if self.augment and np.random.rand() < 0.5:
            x = self.flipped[idx].copy()
        else:
            x = self.features[idx].copy()
        if self.augment:
            # Slight coordinate/distance jitter simulating webcam landmark noise
            noise = np.random.normal(0.0, 0.015, size=x.shape).astype(np.float32)
            noise[-1] = 0.0  # preserve handedness sign
            x = x + noise
            # Mild scale jitter on raw coords and distances [0:78]
            if np.random.rand() < 0.5:
                scale = float(np.random.uniform(0.94, 1.06))
                x[:78] *= scale
        return torch.from_numpy(x), int(self.labels[idx])
