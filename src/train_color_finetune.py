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
    
    # Point to the NEW color dataset
    data_cfg = os.path.join(project_root, 'dataset_color_yolo', 'data.yaml')
    
    # Use the weights from yesterday as a pretrained starting point!
    pretrained_weights = os.path.join(project_root, 'runs', 'detect', 'training_ca_color', 'weights', 'last.pt')

    # 3. Build model from config
    print(f"Loading custom architecture from weights: {pretrained_weights}")
    model = YOLO(pretrained_weights)

    # 5. Device selection
    device = '0' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # 6. Train the model for exactly 20 epochs
    print("Starting training on colored dataset...")
    results = model.train(
        data=data_cfg,
        epochs=20,
        imgsz=640,
        batch=8,
        device=device,
        workers=4 if device != 'cpu' else 0, # Reduced workers for Windows stability
        project=os.path.join(project_root, 'runs', 'detect'),
        name='training_ca_color_20',
        exist_ok=True,
    )
    
    print(f"Training completed! Results saved to runs/detect/training_ca_color_finetune/")

if __name__ == '__main__':
    main()
