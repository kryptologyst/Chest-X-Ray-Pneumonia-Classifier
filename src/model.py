"""Chest X-ray pneumonia classifier using transfer learning with ResNet/EfficientNet."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

logger = logging.getLogger(__name__)


class PneumoniaClassifier(nn.Module):
    """Binary pneumonia classifier with pretrained backbone."""

    def __init__(self, backbone: str = "resnet18", freeze_backbone: bool = True) -> None:
        super().__init__()
        self.backbone_name = backbone
        if backbone == "resnet18":
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif backbone == "efficientnet":
            self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)


class XRayDataset(Dataset):
    """Dataset for chest X-ray images from directory structure."""

    def __init__(self, images: list[np.ndarray], labels: list[int], transform=None) -> None:
        self.images = images
        self.labels = labels
        self.transform = transform or transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx]
        label = self.labels[idx]
        img_t = self.transform(img)
        return img_t, torch.tensor(label, dtype=torch.float32)


class PneumoniaTrainer:
    """Training harness for pneumonia classifier."""

    def __init__(
        self,
        backbone: str = "resnet18",
        lr: float = 1e-3,
        device: str = "cpu",
    ) -> None:
        self.device = device
        self.model = PneumoniaClassifier(backbone=backbone).to(device)
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()), lr=lr
        )
        self.history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        for images, labels in loader:
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(images).squeeze()
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item() * images.size(0)
        return total_loss / len(loader.dataset)

    def validate(self, loader: DataLoader) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images).squeeze()
                loss = self.criterion(outputs, labels)
                total_loss += loss.item() * images.size(0)
                preds = (torch.sigmoid(outputs) > 0.5).float()
                correct += (preds == labels).sum().item()
        return total_loss / len(loader.dataset), correct / len(loader.dataset)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 10,
    ) -> dict[str, list[float]]:
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            logger.info(
                "Epoch %d/%d | Train Loss: %.4f | Val Loss: %.4f | Val Acc: %.3f",
                epoch, epochs, train_loss, val_loss, val_acc,
            )
        return self.history

    def predict(self, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        all_probs = []
        all_labels = []
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(self.device)
                outputs = self.model(images).squeeze()
                probs = torch.sigmoid(outputs).cpu().numpy()
                all_probs.extend(probs.tolist() if probs.ndim == 0 else probs)
                all_labels.extend(labels.numpy().tolist())
        return np.array(all_probs), np.array(all_labels)

    def save(self, path: str) -> None:
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "history": self.history,
            },
            path,
        )
        logger.info("Model saved to %s", path)

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.history = checkpoint.get("history", {})
        logger.info("Model loaded from %s", path)
