import sys
import os
import torch

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ultralytics import YOLO
import ultralytics.nn.tasks as tasks
from models.coordinate_attention import CoordinateAttention

def main():
    # 1. Inject CoordinateAttention into ultralytics tasks namespace
    tasks.CoordinateAttention = CoordinateAttention

    # 2. Define paths
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    last_weights = os.path.join(project_root, 'runs', 'detect', 'training_ca', 'weights', 'last.pt')

    if not os.path.exists(last_weights):
        print(f"Error: {last_weights} not found. Cannot resume.")
        sys.exit(1)

    # 3. Load model with LAST saved weights
    print(f"[*] Resuming model from {last_weights}...")
    model = YOLO(last_weights)

    # 4. Resume training
    print("Resuming training...")
    model.train(resume=True)
    
    print(f"Training completed! Results saved to runs/detect/training_ca/")

if __name__ == '__main__':
    main()
