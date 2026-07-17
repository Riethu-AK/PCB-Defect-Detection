# from ultralytics import YOLO

# print("Training YOLOv8 on PCB Dataset...\n")

# # Load pretrained YOLOv8 Nano model
# model = YOLO("yolov8n.pt")

# # Start training
# model.train(
#     data="dataset/data.yaml",
#     epochs=20,
#     imgsz=640,
#     batch=8,
#     project="results",
#     name="training"
# )

# print("\nTraining Completed Successfully!")


from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    project_root = Path(__file__).resolve().parents[1]
    print("=" * 60)
    print("PCB Defect Detection - YOLOv8 Training")
    print("=" * 60)

    # -------------------------------
    # Check GPU Availability
    # -------------------------------
    if torch.cuda.is_available():
        device = 0
        print(f"GPU Detected : {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version : {torch.version.cuda}")
    else:
        device = "cpu"
        print("WARNING: CUDA not detected.")
        print("Training will run on CPU.")

    print("-" * 60)

    # -------------------------------
    # Verify Dataset
    # -------------------------------
    data_yaml = project_root / "config" / "data.yaml"

    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Dataset configuration not found:\n{data_yaml}"
        )

    print(f"Dataset : {data_yaml}")

    # -------------------------------
    # Load YOLOv8 Nano
    # -------------------------------
    model = YOLO("yolov8n.pt")

    print("\nStarting Training...\n")

    # -------------------------------
    # Train
    # -------------------------------
    model.train(
        data=str(data_yaml),
        epochs=20,
        imgsz=640,
        batch=8,
        device=device,
        workers=0,          # Windows-safe
        cache=False,
        project="results",
        name="training",
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        verbose=True,
        plots=True,
        save=True
    )

    print("\n" + "=" * 60)
    print("Training Completed Successfully!")
    print("=" * 60)

    print("\nBest Model:")
    print(project_root / "runs" / "detect" / "results" / "training" / "weights" / "best.pt")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()