"""Tests for pneumonia classifier."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data import create_dataloaders, generate_synthetic_xray_data
from src.model import PneumoniaClassifier, PneumoniaTrainer, XRayDataset


class TestPneumoniaClassifier:
    def test_forward_shape(self) -> None:
        model = PneumoniaClassifier(backbone="resnet18")
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        assert out.shape == (2, 1)

    def test_efficientnet_forward(self) -> None:
        model = PneumoniaClassifier(backbone="efficientnet")
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        assert out.shape == (2, 1)


class TestXRayDataset:
    def test_length(self) -> None:
        images, labels = generate_synthetic_xray_data(n_samples=20)
        ds = XRayDataset(images, labels)
        assert len(ds) == 20

    def test_getitem(self) -> None:
        images, labels = generate_synthetic_xray_data(n_samples=10)
        ds = XRayDataset(images, labels)
        img, label = ds[0]
        assert img.shape == (3, 224, 224)
        assert label in (0, 1)


class TestPneumoniaTrainer:
    def test_init(self) -> None:
        trainer = PneumoniaTrainer(backbone="resnet18", device="cpu")
        assert trainer.model is not None

    def test_fit(self) -> None:
        images, labels = generate_synthetic_xray_data(n_samples=40)
        train_loader, val_loader = create_dataloaders(images, labels, batch_size=8)
        trainer = PneumoniaTrainer(backbone="resnet18", device="cpu")
        history = trainer.fit(train_loader, val_loader, epochs=2)
        assert "train_loss" in history
        assert "val_acc" in history
        assert len(history["train_loss"]) == 2

    def test_predict(self) -> None:
        images, labels = generate_synthetic_xray_data(n_samples=20)
        _, val_loader = create_dataloaders(images, labels, batch_size=8)
        trainer = PneumoniaTrainer(backbone="resnet18", device="cpu")
        probs, true_labels = trainer.predict(val_loader)
        assert len(probs) == len(true_labels)
        assert np.all((probs >= 0) & (probs <= 1))

    def test_save_load(self, tmp_path) -> None:
        trainer = PneumoniaTrainer(backbone="resnet18", device="cpu")
        path = str(tmp_path / "pneumonia.pt")
        trainer.save(path)
        trainer2 = PneumoniaTrainer(backbone="resnet18", device="cpu")
        trainer2.load(path)

    def test_synthetic_data(self) -> None:
        images, labels = generate_synthetic_xray_data(n_samples=20)
        assert len(images) == 20
        assert len(labels) == 20
        assert set(labels).issubset({0, 1})
