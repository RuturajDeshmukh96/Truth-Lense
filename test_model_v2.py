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

# Load face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Load indices
if os.path.exists(CLASS_INDICES_PATH):
    with open(CLASS_INDICES_PATH, "r") as f:
        class_indices = json.load(f)
else:
    class_indices = {"Fake": 0, "Real": 1}
index_to_label = {v: k for k, v in class_indices.items()}

def _extract_and_preprocess_face(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    if len(faces) > 0:
        (x, y, w, h) = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
        face_img = frame_bgr[y:y+h, x:x+w]
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        face_img = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
        face_img = np.expand_dims(face_img, axis=0)
        face_img = preprocess_input(face_img.astype(np.float32))
        return face_img, True
    return None, False

# Sample files
if os.path.exists(REAL_DIR):
    files = [f for f in os.listdir(REAL_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:5]
    print(f"\nTesting {len(files)} files from {REAL_DIR} with FACE DETECTION...")
    for f in files:
        path = os.path.join(REAL_DIR, f)
        img = cv2.imread(path)
        
        # Try face first
        processed, found = _extract_and_preprocess_face(img)
        mode = "Face" if found else "Full"
        
        if not found:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
            processed = preprocess_input(np.expand_dims(img_resized, axis=0).astype(np.float32))
        
        raw_pred = model.predict(processed, verbose=0)[0][0]
        label = index_to_label.get(1 if raw_pred > 0.5 else 0, "AI_Generated")
        print(f"{f} ({mode}): raw={raw_pred:.4f} -> {label}")
else:
    print(f"Directory {REAL_DIR} not found.")
