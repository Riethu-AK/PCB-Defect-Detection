# YOLOv8 PCB Defect Detection

End-to-end PCB defect detection using YOLOv8 with support for training and inference workflows.

## Features

- YOLOv8-based training pipeline for PCB defect classes
- Inference script for batch prediction on test images
- Dataset config included (`config/data.yaml`)
- Release-ready repository layout (code/config/docs + trained model)

## Project Structure

```text
.
├── config/
│   └── data.yaml
├── models/
│   └── best.pt
├── src/
│   ├── predict.py
│   ├── test_environment.py
│   └── train.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset

This repository does **not** include the dataset images.  
The dataset used is Roboflow DeepPCB (YOLOv8 format):
- URL: https://universe.roboflow.com/tack-hwa-wong-zak5u/deeppcb-4dhir/dataset/5
- License: CC BY 4.0

After downloading, place data in:

```text
dataset/
├── train/images
├── train/labels
├── valid/images
├── valid/labels
├── test/images
└── test/labels
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Training

```bash
python src/train.py
```

Training uses `config/data.yaml` and starts from `yolov8n.pt` (auto-downloaded by Ultralytics if missing).

## Inference

```bash
python src/predict.py
```

Inference expects the trained model at:

```text
models/best.pt
```

## Trained Model

- `models/best.pt` is included for reproducibility.
- Model size is below GitHub's 100 MB file size limit.

## Notes

- Training outputs (`runs/`, `results/`), virtual environments, caches, and local datasets are intentionally ignored via `.gitignore`.
