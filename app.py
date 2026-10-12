import os
import time
import uuid
import torch
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import ultralytics.nn.tasks as tasks

# IMPORTANT: Dynamic Injection for custom CA model if used
try:
    from models.coordinate_attention import CoordinateAttention
    tasks.CoordinateAttention = CoordinateAttention
except ImportError:
    pass # Will gracefully degrade if coordinate_attention.py is missing

app = Flask(__name__)

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
OUTPUT_FOLDER = os.path.join(BASE_DIR, 'outputs')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 # 16 MB limit

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Device Selection
device = '0' if torch.cuda.is_available() else 'cpu'
print(f"[*] Detected device: {device.upper()}")

# Find Best Model
CA_MODEL_PATH_20 = os.path.join(BASE_DIR, 'runs', 'detect', 'training_ca_color_20', 'weights', 'best.pt')
CA_MODEL_PATH_FINETUNE = os.path.join(BASE_DIR, 'runs', 'detect', 'training_ca_color_finetune', 'weights', 'best.pt')
CA_MODEL_PATH_DEFAULT = os.path.join(BASE_DIR, 'models', 'best_ca.pt')
BASELINE_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'best.pt')

model_path_to_load = None
CA_MODEL_PATH = None
if os.path.exists(CA_MODEL_PATH_20):
    CA_MODEL_PATH = CA_MODEL_PATH_20
    print("[*] Found 20-Epoch CA Model in runs!")
elif os.path.exists(CA_MODEL_PATH_FINETUNE):
    CA_MODEL_PATH = CA_MODEL_PATH_FINETUNE
    print("[*] Found 6-Epoch CA Model in runs!")
elif os.path.exists(CA_MODEL_PATH_DEFAULT):
    CA_MODEL_PATH = CA_MODEL_PATH_DEFAULT
    print("[*] Found CA Model in models/best_ca.pt!")
elif os.path.exists(BASELINE_MODEL_PATH):
    model_path_to_load = BASELINE_MODEL_PATH
    print("[*] Found Baseline Model!")
else:
    print("[!] WARNING: No best.pt found. Please ensure a trained model exists.")

# Load Models
models_dict = {}
if os.path.exists(BASELINE_MODEL_PATH):
    print(f"[*] Loading Baseline Model from {BASELINE_MODEL_PATH}...")
    models_dict['baseline'] = YOLO(BASELINE_MODEL_PATH)

if CA_MODEL_PATH and os.path.exists(CA_MODEL_PATH):
    print(f"[*] Loading CA Model from {CA_MODEL_PATH}...")
    models_dict['ca'] = YOLO(CA_MODEL_PATH)

if not models_dict:
    print("[!] WARNING: No models found. Please ensure a trained model exists.")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not models_dict:
        return jsonify({'error': 'No models loaded on server.'}), 500
        
    model_type = request.form.get('model_type', 'ca') # Default to 'ca' if not provided
    if model_type not in models_dict:
        return jsonify({'error': f"Model '{model_type}' not available on server."}), 400
        
    model = models_dict[model_type]

    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    if file and allowed_file(file.filename):
        # Secure filename and add unique ID
        original_filename = secure_filename(file.filename)
        file_id = str(uuid.uuid4())[:8]
        filename = f"{file_id}_{original_filename}"
        
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Inference
            start_time = time.time()
            results = model.predict(source=filepath, device=device, save=False, conf=0.15)
            inference_time = round((time.time() - start_time) * 1000, 2) # in ms
            
            result = results[0]
            
            # Save annotated image
            output_filename = f"pred_{filename}"
            output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
            result.save(filename=output_path)
            
            # Extract detection data
            detections = []
            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                class_name = model.names[cls_id]
                confidence = round(box.conf[0].item() * 100, 2)
                # bounding box: [x1, y1, x2, y2]
                bbox = box.xyxy[0].tolist()
                bbox = [round(x) for x in bbox]
                
                detections.append({
                    'class': class_name,
                    'confidence': confidence,
                    'bbox': f"({bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]})"
                })
                
            return jsonify({
                'success': True,
                'inference_time': f"{inference_time} ms",
                'total_defects': len(detections),
                'detections': detections,
                'output_image_url': f"/outputs/{output_filename}"
            })
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500
            
    return jsonify({'error': 'Invalid file format. Only JPG, JPEG, PNG allowed.'}), 400

@app.route('/outputs/<filename>')
def serve_output(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)
