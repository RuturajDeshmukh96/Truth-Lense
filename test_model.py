import os
import cv2
import numpy as np
import json
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Path settings
MODEL_PATH = "model/deepfake_model.keras"
CLASS_INDICES_PATH = "model/class_indices.json"
REAL_DIR = "dataset_ai/train/Real"
IMG_SIZE = 160

# Load model
model = load_model(MODEL_PATH)

# Load indices
if os.path.exists(CLASS_INDICES_PATH):
    with open(CLASS_INDICES_PATH, "r") as f:
        class_indices = json.load(f)
else:
    class_indices = {"Fake": 0, "Real": 1}
index_to_label = {v: k for k, v in class_indices.items()}

# Sample files
if os.path.exists(REAL_DIR):
    files = [f for f in os.listdir(REAL_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:5]
    print(f"\nTesting {len(files)} files from {REAL_DIR}...")
    for f in files:
        path = os.path.join(REAL_DIR, f)
        img = cv2.imread(path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
        processed = preprocess_input(np.expand_dims(img_resized, axis=0).astype(np.float32))
        
        raw_pred = model.predict(processed, verbose=0)[0][0]
        label = index_to_label.get(1 if raw_pred > 0.5 else 0, "Unknown")
        print(f"{f}: raw={raw_pred:.4f} -> {label}")
else:
    print(f"Directory {REAL_DIR} not found.")
