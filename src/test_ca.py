import sys
import os

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ultralytics import YOLO
import ultralytics.nn.tasks as tasks
from models.coordinate_attention import CoordinateAttention

def main():
    # Inject CoordinateAttention into ultralytics tasks namespace
    tasks.CoordinateAttention = CoordinateAttention

    print("Building custom YOLOv8n-CA model...")
    model_cfg = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'yolov8n-ca.yaml'))
    
    try:
        model = YOLO(model_cfg)
        print("\nModel built successfully!")
        print("\nModel Architecture Summary:")
        model.info()
        print("\nCoordinate Attention is successfully integrated into the architecture.")
    except Exception as e:
        print(f"\nFailed to build model: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
