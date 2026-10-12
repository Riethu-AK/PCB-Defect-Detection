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
    model_cfg = os.path.join(project_root, 'models', 'yolov8n-ca.yaml')
    data_cfg = os.path.join(project_root, 'dataset', 'data.yaml')
    pretrained_weights = os.path.join(project_root, 'yolov8n.pt')

    # 3. Build model from config
    print(f"Loading custom architecture from {model_cfg}")
    model = YOLO(model_cfg)
    
    # 4. Load pretrained weights where possible (transfer learning)
    if os.path.exists(pretrained_weights):
        print(f"Loading pretrained weights from {pretrained_weights}")
        model.load(pretrained_weights)
    else:
        print(f"Pretrained weights {pretrained_weights} not found. Training from scratch.")

    # 5. Device selection
    device = '0' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # 6. Train the model
    print("Starting training...")
    results = model.train(
        data=data_cfg,
        epochs=5,
        imgsz=640,
        batch=8,
        device=device,
        workers=4 if device != 'cpu' else 0, # Reduced workers for Windows stability
        project=os.path.join(project_root, 'runs', 'detect'),
        name='training_ca_color',
        exist_ok=True,  # Overwrite if exists to prevent multiple CA folders during debugging
        pretrained=True, resume=True
    )
    
    print(f"Training completed! Results saved to runs/detect/training_ca/")

if __name__ == '__main__':
    # Required for Windows multiprocessing compatibility
    main()
