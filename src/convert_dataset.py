import os
import xml.etree.ElementTree as ET
import shutil
import random

random.seed(42)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
BASE_DIR = os.path.join(PROJECT_ROOT, "dataset_color")
OUT_DIR = os.path.join(PROJECT_ROOT, "dataset_color_yolo")

class_map = {
    'spurious_copper': 0,
    'mouse_bite': 1,
    'open_circuit': 2,
    'missing_hole': 3,
    'short': 4,
    'spur': 5
}

def main():
    if not os.path.exists(BASE_DIR):
        print(f"Error: {BASE_DIR} not found. Please extract dataset into dataset_color/")
        return

    os.makedirs(os.path.join(OUT_DIR, 'images', 'train'), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, 'images', 'val'), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, 'labels', 'train'), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, 'labels', 'val'), exist_ok=True)

    ann_dir = os.path.join(BASE_DIR, 'Annotations')
    img_dir = os.path.join(BASE_DIR, 'images')

    for class_folder in os.listdir(ann_dir):
        class_ann_path = os.path.join(ann_dir, class_folder)
        class_img_path = os.path.join(img_dir, class_folder)
        
        if not os.path.isdir(class_ann_path):
            continue
            
        xml_files = [f for f in os.listdir(class_ann_path) if f.endswith('.xml')]
        random.shuffle(xml_files)
        
        split_idx = int(0.8 * len(xml_files))
        train_files = xml_files[:split_idx]
        val_files = xml_files[split_idx:]
        
        for split, files in [('train', train_files), ('val', val_files)]:
            for xml_file in files:
                xml_path = os.path.join(class_ann_path, xml_file)
                img_file = xml_file.replace('.xml', '.jpg')
                img_path = os.path.join(class_img_path, img_file)
                
                if not os.path.exists(img_path):
                    print(f"Missing image for {xml_file}")
                    continue
                    
                # Copy image
                dest_img = os.path.join(OUT_DIR, 'images', split, img_file)
                shutil.copy2(img_path, dest_img)
                
                # Parse XML and create label
                tree = ET.parse(xml_path)
                root = tree.getroot()
                
                size = root.find('size')
                w = int(size.find('width').text)
                h = int(size.find('height').text)
                
                dest_label = os.path.join(OUT_DIR, 'labels', split, xml_file.replace('.xml', '.txt'))
                
                with open(dest_label, 'w') as f:
                    for obj in root.findall('object'):
                        name = obj.find('name').text.lower()
                        if name not in class_map:
                            print(f"Unknown class {name} in {xml_file}")
                            continue
                        cls_id = class_map[name]
                        
                        xmlbox = obj.find('bndbox')
                        xmin = float(xmlbox.find('xmin').text)
                        xmax = float(xmlbox.find('xmax').text)
                        ymin = float(xmlbox.find('ymin').text)
                        ymax = float(xmlbox.find('ymax').text)
                        
                        # YOLO format: x_center, y_center, width, height (normalized)
                        x_center = ((xmin + xmax) / 2.0) / w
                        y_center = ((ymin + ymax) / 2.0) / h
                        bw = (xmax - xmin) / w
                        bh = (ymax - ymin) / h
                        
                        f.write(f"{cls_id} {x_center} {y_center} {bw} {bh}\n")

    # Create data.yaml
    yaml_content = f"""path: {OUT_DIR}
train: images/train
val: images/val
test: images/val

names:
  0: copper
  1: mousebite
  2: open
  3: pin-hole
  4: short
  5: spur
"""
    with open(os.path.join(OUT_DIR, 'data.yaml'), 'w') as f:
        f.write(yaml_content)

    print("Conversion complete!")

if __name__ == '__main__':
    main()
