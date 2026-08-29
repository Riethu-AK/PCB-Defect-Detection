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
    weights_path = os.path.join(project_root, 'runs', 'detect', 'training_ca', 'weights', 'best.pt')
    data_cfg = os.path.join(project_root, 'dataset', 'data.yaml')

    if not os.path.exists(weights_path):
        print(f"Error: Trained weights not found at {weights_path}")
        print("Please train the model using src/train_ca.py first.")
        sys.exit(1)

    # 3. Load model with trained weights
    print(f"Loading model with weights from {weights_path}")
    model = YOLO(weights_path)
    
    # 4. Run validation on test split
    print("Starting validation on the TEST split...")
    metrics = model.val(
        data=data_cfg,
        split='test',
        device='0' if torch.cuda.is_available() else 'cpu',
        project=os.path.join(project_root, 'runs', 'detect'),
        name='val_ca',
        exist_ok=True
    )
    
    # 5. Print metrics
    print("\n" + "="*40)
    print("VALIDATION RESULTS (TEST SPLIT)")
    print("="*40)
    
    # Extract overall metrics
    precision = metrics.results_dict.get('metrics/precision(B)', 0.0)
    recall = metrics.results_dict.get('metrics/recall(B)', 0.0)
    map50 = metrics.results_dict.get('metrics/mAP50(B)', 0.0)
    map50_95 = metrics.results_dict.get('metrics/mAP50-95(B)', 0.0)
    
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"mAP@50:      {map50:.4f}")
    print(f"mAP@50-95:   {map50_95:.4f}")
    print("="*40)

if __name__ == '__main__':
    # Required for Windows multiprocessing compatibility
    main()
