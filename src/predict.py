# from ultralytics import YOLO
# import torch
# import time
# from pathlib import Path

# print("=" * 60)
# print("PCB Defect Detection")
# print("=" * 60)

# # -----------------------------
# # Model Path
# # -----------------------------
# PROJECT_ROOT = Path(__file__).resolve().parents[1]
# MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"

# if not MODEL_PATH.exists():
#     raise FileNotFoundError(
#         f"Model not found:\n{MODEL_PATH}"
#     )

# # -----------------------------
# # Load Model
# # -----------------------------
# model = YOLO(str(MODEL_PATH))

# print("\nModel Loaded Successfully!")

# print("\nClasses:")
# print(model.names)

# # -----------------------------
# # GPU Check
# # -----------------------------
# if torch.cuda.is_available():
#     print("\nGPU :", torch.cuda.get_device_name(0))
#     device = 0
# else:
#     print("\nCUDA NOT AVAILABLE")
#     device = "cpu"

# # -----------------------------
# # Image Folder
# # -----------------------------
# IMAGE_PATH = PROJECT_ROOT / "dataset" / "test" / "images"

# if not IMAGE_PATH.exists():
#     raise FileNotFoundError(
#         f"Image folder not found:\n{IMAGE_PATH}"
#     )

# print("\nImage Folder :", IMAGE_PATH)

# # -----------------------------
# # Prediction
# # -----------------------------
# start = time.time()

# results = model.predict(
#     source=str(IMAGE_PATH),
#     conf=0.25,
#     device=device,          # Use GPU
#     save=True,
#     show=False,
#     save_conf=True,
#     save_txt=True,
#     project="results",
#     name="predictions",
#     exist_ok=True,
#     verbose=True
# )

# end = time.time()

# print("\nPrediction Completed Successfully!")
# print(f"Time Taken : {end-start:.2f} seconds")

# print("\nResults Saved At:")
# print(PROJECT_ROOT / "results" / "predictions")

from ultralytics import YOLO
import torch
import time
from pathlib import Path


def main():
    # ============================================================
    # PCB DEFECT DETECTION SYSTEM
    # ============================================================

    print("=" * 60)
    print("PCB Defect Detection")
    print("=" * 60)

    # ------------------------------------------------------------
    # Project Paths
    # ------------------------------------------------------------

    PROJECT_ROOT = Path(__file__).resolve().parents[1]

    MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
    DATA_YAML = PROJECT_ROOT / "dataset" / "data.yaml"
    IMAGE_PATH = PROJECT_ROOT / "dataset" / "test" / "images"

    # ------------------------------------------------------------
    # Check Required Files
    # ------------------------------------------------------------

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found:\n{MODEL_PATH}")

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"data.yaml not found:\n{DATA_YAML}")

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Image folder not found:\n{IMAGE_PATH}")

    # ------------------------------------------------------------
    # Load Model
    # ------------------------------------------------------------

    model = YOLO(str(MODEL_PATH))

    print("\nModel Loaded Successfully!")

    print("\nClasses:")
    print(model.names)

    # ------------------------------------------------------------
    # GPU Check
    # ------------------------------------------------------------

    if torch.cuda.is_available():
        device = 0
        print("\nGPU :", torch.cuda.get_device_name(0))
    else:
        device = "cpu"
        print("\nCUDA NOT AVAILABLE")

    print("\nImage Folder :", IMAGE_PATH)

    # ============================================================
    # Prediction
    # ============================================================

    print("\n" + "=" * 60)
    print("Running Prediction...")
    print("=" * 60)

    start = time.time()

    results = model.predict(
        source=str(IMAGE_PATH),
        conf=0.25,
        device=device,
        save=True,
        show=False,
        save_conf=True,
        save_txt=True,
        project=str(PROJECT_ROOT / "runs" / "detect" / "results"),
        name="predictions",
        exist_ok=True,
        verbose=True
    )

    prediction_time = time.time() - start

    print("\nPrediction Completed Successfully!")
    print(f"Prediction Time : {prediction_time:.2f} seconds")

    print("\nPrediction Results Saved At:")
    print(PROJECT_ROOT / "runs" / "detect" / "results" / "predictions")

    # ============================================================
    # Validation
    # ============================================================

    print("\n" + "=" * 60)
    print("Running Model Validation...")
    print("=" * 60)

    val_start = time.time()

    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        device=device,
        workers=0,        # Important for Windows
        verbose=False
    )

    validation_time = time.time() - val_start

    # ============================================================
    # Performance Metrics
    # ============================================================

    print("\n" + "=" * 60)
    print("MODEL PERFORMANCE")
    print("=" * 60)

    print(f"Precision      : {metrics.box.mp * 100:.2f}%")
    print(f"Recall         : {metrics.box.mr * 100:.2f}%")
    print(f"mAP@50         : {metrics.box.map50 * 100:.2f}%")
    print(f"mAP@50-95      : {metrics.box.map * 100:.2f}%")

    print("=" * 60)

    print(f"\nValidation Time : {validation_time:.2f} seconds")

    print("\nValidation Results Saved At:")
    print(PROJECT_ROOT / "runs" / "detect" / "val")

    print("\n" + "=" * 60)
    print("PCB Defect Detection Completed Successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()