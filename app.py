"""Streamlit dashboard for chest X-ray pneumonia classification."""

from __future__ import annotations

import numpy as np
import streamlit as st

from src.data import create_dataloaders, generate_synthetic_xray_data
from src.model import PneumoniaTrainer
from src.visualizer import (
    plot_confusion_matrix_heatmap,
    plot_roc,
    plot_sample_predictions,
    plot_training_history,
)

st.set_page_config(page_title="Pneumonia Classifier", layout="wide")
st.title("Chest X-Ray Pneumonia Classifier")
st.caption("Transfer learning with ResNet/EfficientNet for medical image classification")

tab1, tab2, tab3 = st.tabs(["Train", "Evaluate", "About"])

with tab1:
    st.header("Train Model")
    col1, col2, col3 = st.columns(3)
    with col1:
        backbone = st.selectbox("Backbone", ["resnet18", "efficientnet"])
        epochs = st.slider("Epochs", 2, 30, 10)
    with col2:
        batch_size = st.selectbox("Batch Size", [8, 16, 32], index=1)
        lr = st.select_slider("Learning Rate", options=[1e-4, 3e-4, 1e-3, 3e-3], value=1e-3)
    with col3:
        device = st.selectbox("Device", ["cpu", "mps"], index=0)

    if st.button("Train Model", type="primary"):
        images, labels = generate_synthetic_xray_data(n_samples=200)
        train_loader, val_loader = create_dataloaders(images, labels, batch_size=batch_size)

        with st.spinner("Training..."):
            trainer = PneumoniaTrainer(backbone=backbone, lr=lr, device=device)
            history = trainer.fit(train_loader, val_loader, epochs=epochs)

        st.success(f"Training complete! Best accuracy: {max(history['val_acc']):.3f}")
        plot_training_history(history, save_path="/tmp/pneumonia_history.png")
        st.image("/tmp/pneumonia_history.png")

with tab2:
    st.header("Evaluate Model")
    st.info("Use CLI to evaluate a saved model: `python -m src.main evaluate --model-path model.pt`")
    if st.button("Quick Evaluation (Synthetic Data)"):
        images, labels = generate_synthetic_xray_data(n_samples=100)
        _, val_loader = create_dataloaders(images, labels, batch_size=16)
        trainer = PneumoniaTrainer(backbone="resnet18", device="cpu")
        trainer.fit(*create_dataloaders(images, labels, batch_size=16), epochs=3)
        probs, true_labels = trainer.predict(val_loader)
        preds = (probs > 0.5).astype(int)
        acc = (preds == true_labels).mean()

        cols = st.columns(3)
        cols[0].metric("Accuracy", f"{acc:.3f}")
        cols[1].metric("Samples", len(true_labels))
        cols[2].metric("Pneumonia Detected", int(preds.sum()))

        plot_confusion_matrix_heatmap(true_labels, preds, save_path="/tmp/pneumonia_cm.png")
        st.image("/tmp/pneumonia_cm.png", width=400)

with tab3:
    st.header("About This Project")
    st.markdown("""
    **Medical AI Disclaimer**: This is an educational project using synthetic data.
    It is NOT intended for clinical use.

    **How it works**:
    1. **Transfer Learning**: Uses pretrained ResNet-18 or EfficientNet-B0
    2. **Fine-tuning**: Only the classifier head is trained initially
    3. **Binary Classification**: Normal vs Pneumonia
    4. **Grad-CAM**: (Optional) Visualizes which regions influenced the decision

    **Real dataset**: Replace synthetic data with the [Kaggle Chest X-Ray Dataset](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)
    """)
