# from ultralytics import YOLO
# import os

# print("\nPCB Defect Detection\n")

# # Load YOUR trained model
# model = YOLO("runs/detect/results/training/weights/best.pt")

# # Test images
# image_path = "dataset/test/images"

# # Run prediction
# model.predict(
#     source=image_path,
#     conf=0.25,
#     save=True,
#     show=False,
#     project="results",
#     name="predictions",
#     exist_ok=True
# )

# print("✔ Detection completed.")
# print("✔ Results saved in results/predictions")

from ultralytics import YOLO
import torch
import time
from pathlib import Path

print("=" * 60)
print("PCB Defect Detection")
print("=" * 60)

# -----------------------------
# Model Path
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}"
    )

# -----------------------------
# Load Model
# -----------------------------
model = YOLO(str(MODEL_PATH))

print("\nModel Loaded Successfully!")

print("\nClasses:")
print(model.names)

# -----------------------------
# GPU Check
# -----------------------------
if torch.cuda.is_available():
    print("\nGPU :", torch.cuda.get_device_name(0))
    device = 0
else:
    print("\nCUDA NOT AVAILABLE")
    device = "cpu"

# -----------------------------
# Image Folder
# -----------------------------
IMAGE_PATH = PROJECT_ROOT / "dataset" / "test" / "images"

if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        f"Image folder not found:\n{IMAGE_PATH}"
    )

print("\nImage Folder :", IMAGE_PATH)

# -----------------------------
# Prediction
# -----------------------------
start = time.time()

results = model.predict(
    source=str(IMAGE_PATH),
    conf=0.25,
    device=device,          # Use GPU
    save=True,
    show=False,
    save_conf=True,
    save_txt=True,
    project="results",
    name="predictions",
    exist_ok=True,
    verbose=True
)

end = time.time()

print("\nPrediction Completed Successfully!")
print(f"Time Taken : {end-start:.2f} seconds")

print("\nResults Saved At:")
print(PROJECT_ROOT / "results" / "predictions")