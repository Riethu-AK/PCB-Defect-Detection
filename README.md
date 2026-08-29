# CircuitEye - Intelligent PCB Defect Detection System

End-to-end PCB defect detection using YOLOv8 with support for training, inference, custom Coordinate Attention models, and a modern Flask Web UI dashboard.

## Features

- **Baseline YOLOv8n Pipeline**: Clean training and inference logic.
- **Coordinate Attention Integration**: Custom PyTorch module integrated into YOLOv8n (P3, P4, P5 feature layers) without modifying the core Ultralytics library.
- **Modern Web UI**: A responsive, industrial-themed local dashboard built with Flask, HTML, CSS, and JS to upload and preview defect predictions interactively.
- **Batch Inference**: Script provided for programmatic batch prediction.

## Project Structure

```text
.
├── dataset/             # (Not included in repo - see instructions below)
├── models/
│   ├── best.pt                    # Pre-trained Baseline YOLOv8n weights
│   ├── coordinate_attention.py    # Custom Attention PyTorch Module
│   └── yolov8n-ca.yaml            # Custom Architecture configuration
├── src/
│   ├── predict.py       # Standard inference script
│   ├── train.py         # Standard baseline training script
│   ├── test_ca.py       # Architecture builder test for Coordinate Attention
│   ├── train_ca.py      # Custom training script for Coordinate Attention
│   ├── resume_ca.py     # Script to safely resume CA training from last.pt
│   └── val_ca.py        # Validation script for testing CA models
├── templates/
│   └── index.html       # Web UI Dashboard Template
├── static/
│   ├── style.css        # Dashboard Styles
│   └── script.js        # Dashboard Logic
├── app.py               # Flask Web Server
├── requirements.txt     # Python Dependencies
└── README.md
```

## Dataset

This repository does **not** include the dataset images to respect GitHub storage limits.  
The dataset used is **Roboflow DeepPCB** (YOLOv8 format).
- **URL:** [https://universe.roboflow.com/tack-hwa-wong-zak5u/deeppcb-4dhir/dataset/5](https://universe.roboflow.com/tack-hwa-wong-zak5u/deeppcb-4dhir/dataset/5)

After downloading the YOLOv8 formatted dataset, place it in the project root like this:

```text
dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

## Setup & Installation

**1. Create a Virtual Environment**
```bash
python -m venv venv311
```

**2. Activate the Environment**
*Windows (PowerShell):*
```powershell
venv311\Scripts\activate
```
*Mac/Linux:*
```bash
source venv311/bin/activate
```

**3. Install Dependencies**
```bash
pip install -r requirements.txt
```

---

## Running the Web UI Dashboard

The easiest way to interact with the trained model is through the Flask Web UI. It automatically detects and loads **both** the baseline model and the custom Coordinate Attention model into memory. You can select which model to use via a dropdown menu, making side-by-side comparison effortless!

**1. Start the Flask Server**
```bash
python app.py
```

**2. Access the UI**
Open your web browser and navigate to:
[http://127.0.0.1:5000](http://127.0.0.1:5000)

*You can drag and drop PCB images from your `dataset/test/images` folder to see the defect detection in action!*

---

## Running Scripts Manually

### Baseline Model
**Training:**
```bash
python src/train.py
```
**Inference (Batch):**
```bash
python src/predict.py
```

### Coordinate Attention Model
**1. Test the Architecture:**
Run this to verify that the custom CA modules hook into the YOLO layers properly before training.
```bash
python src/test_ca.py
```

**2. Train the CA Model:**
This script is Windows-safe and outputs directly to `runs/detect/training_ca/`.
```bash
python src/train_ca.py
```

**3. Resume CA Model Training:**
If you interrupted training, use this script to safely reload `last.pt` and resume.
```bash
python src/resume_ca.py
```

**4. Validate the CA Model:**
Tests the trained weights on the `test` split to generate Precision, Recall, and mAP metrics.
```bash
python src/val_ca.py
```

---

## Notes
- `models/best.pt` is the 97% mAP@50 baseline model included for reproducibility.
- Training outputs (`runs/`, `results/`), temporary UI images (`uploads/`, `outputs/`), and local datasets are intentionally ignored via `.gitignore`.
