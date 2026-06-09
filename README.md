# Chest X-Ray Pneumonia Classifier

**Medical image classification** using transfer learning with ResNet and EfficientNet.

## Overview

- Pretrained ResNet-18 and EfficientNet-B0 backbones
- Binary classification: Normal vs Pneumonia
- Training history visualization
- Confusion matrix and ROC curve
- **Streamlit dashboard** with training and evaluation
- ⚠️ Educational project — NOT for clinical use

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
# CLI: python -m src.main train --backbone resnet18 --epochs 10
# CLI: python -m src.main evaluate --model-path model.pt
pytest tests/ -v
```

## Docker

```bash
docker compose up --build
```

## License

MIT
# Chest-X-Ray-Pneumonia-Classifier
