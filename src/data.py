"""Data utilities for chest X-ray pneumonia classification."""

from __future__ import annotations

import logging

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from src.model import XRayDataset

logger = logging.getLogger(__name__)


def generate_synthetic_xray_data(
    n_samples: int = 200,
    img_size: int = 224,
    random_state: int = 42,
) -> tuple[list[np.ndarray], list[int]]:
    rng = np.random.RandomState(random_state)
    n_normal = n_samples // 2
    n_pneumonia = n_samples - n_normal

    images = []
    labels = []

    for _ in range(n_normal):
        img = rng.randint(0, 180, (img_size, img_size, 3), dtype=np.uint8)
        images.append(img)
        labels.append(0)

    for _ in range(n_pneumonia):
        img = rng.randint(40, 255, (img_size, img_size, 3), dtype=np.uint8)
        noise = rng.randint(0, 60, (img_size, img_size, 3), dtype=np.uint8)
        img = np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)
        images.append(img)
        labels.append(1)

    combined = list(zip(images, labels))
    rng.shuffle(combined)
    images, labels = zip(*combined)

    logger.info("Generated %d synthetic X-ray images", n_samples)
    return list(images), list(labels)


def create_dataloaders(
    images: list[np.ndarray],
    labels: list[int],
    batch_size: int = 16,
    val_split: float = 0.2,
    random_state: int = 42,
) -> tuple[DataLoader, DataLoader]:
    X_train, X_val, y_train, y_val = train_test_split(
        images, labels, test_size=val_split, random_state=random_state, stratify=labels
    )
    train_ds = XRayDataset(X_train, y_train)
    val_ds = XRayDataset(X_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    logger.info("Train: %d, Val: %d", len(train_ds), len(val_ds))
    return train_loader, val_loader
