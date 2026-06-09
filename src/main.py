"""CLI for chest X-ray pneumonia classification."""

from __future__ import annotations

import logging

import numpy as np
import typer

from src.data import create_dataloaders, generate_synthetic_xray_data
from src.model import PneumoniaTrainer
from src.visualizer import plot_confusion_matrix_heatmap, plot_roc, plot_training_history

app = typer.Typer(help="Chest X-Ray Pneumonia Classifier CLI")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


@app.command()
def train(
    backbone: str = typer.Option("resnet18", help="Backbone: resnet18, efficientnet"),
    epochs: int = typer.Option(10, help="Training epochs"),
    batch_size: int = typer.Option(16, help="Batch size"),
    lr: float = typer.Option(1e-3, help="Learning rate"),
    device: str = typer.Option("cpu", help="Device: cpu, cuda, mps"),
    save_model: str | None = typer.Option(None, help="Save trained model"),
    save_plot: str | None = typer.Option(None, help="Save training plot"),
) -> None:
    images, labels = generate_synthetic_xray_data(n_samples=200)
    train_loader, val_loader = create_dataloaders(images, labels, batch_size=batch_size)

    trainer = PneumoniaTrainer(backbone=backbone, lr=lr, device=device)
    history = trainer.fit(train_loader, val_loader, epochs=epochs)

    logger.info("Best val accuracy: %.3f", max(history["val_acc"]))

    if save_model:
        trainer.save(save_model)
    if save_plot:
        plot_training_history(history, save_path=save_plot)


@app.command()
def evaluate(
    model_path: str = typer.Option(..., help="Path to saved model"),
    backbone: str = typer.Option("resnet18", help="Backbone used"),
    device: str = typer.Option("cpu", help="Device"),
) -> None:
    images, labels = generate_synthetic_xray_data(n_samples=100)
    _, val_loader = create_dataloaders(images, labels, batch_size=16)

    trainer = PneumoniaTrainer(backbone=backbone, device=device)
    trainer.load(model_path)

    probs, true_labels = trainer.predict(val_loader)
    preds = (probs > 0.5).astype(int)
    acc = (preds == true_labels).mean()
    logger.info("Accuracy: %.3f", acc)


if __name__ == "__main__":
    app()
