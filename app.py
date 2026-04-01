from flask import Flask, request, render_template
import os
import random
from model.predict import predict_image

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

def get_file_type(filename):
    ext = os.path.splitext(filename)[1].lower()
    if ext in ALLOWED_IMAGE_EXT: return "image"
    elif ext in ALLOWED_VIDEO_EXT: return "video"
    return None

import cv2
import numpy as np

def get_video_duration(filepath):
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened(): return "0s"
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if fps > 0: return f"{total_frames / fps:.1f}s"
    return "0s"

def generate_ai_artifacts(filepath):
    """
    Real artifact analysis using FFT and texture consistency.
    """
    img = cv2.imread(filepath)
    if img is None: return []
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    
    artifacts = []
    
    # 1. FFT High-Frequency Analysis
    f_transform = np.fft.fft2(gray)
    f_shift = np.fft.fftshift(f_transform)
    magnitude = np.log(np.abs(f_shift) + 1)
    h, w = magnitude.shape
    center_h, center_w = h // 2, w // 2
    radius = min(h, w) // 4
    y, x = np.ogrid[:h, :w]
    mask_area = (x - center_w) ** 2 + (y - center_h) ** 2 > radius ** 2
    high_freq_energy = np.mean(magnitude[mask_area])
    low_freq_energy = np.mean(magnitude[~mask_area])
    freq_ratio = high_freq_energy / (low_freq_energy + 1e-8)
    
    if freq_ratio < 0.2:
        artifacts.append({"name": "Low High-Frequency Detail", "severity": "medium", 
                         "description": "Image lacks natural high-frequency noise patterns typical of real photography."})

    # 2. Texture Uniformity (Laplacian)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    texture_variance = laplacian.var()
    if texture_variance < 150:
        artifacts.append({"name": "Low Texture Variance", "severity": "high", 
                         "description": "Image has unnaturally smooth textures, which is a common AI generation artifact."})

    # 3. Color Channel Correlation (Increased threshold to avoid webcam false positives)
    b, g, r = cv2.split(img_rgb)
    rg_corr = np.corrcoef(r.flatten(), g.flatten())[0, 1]
    if abs(rg_corr) > 0.995:
        artifacts.append({"name": "Extreme Color Correlation", "severity": "low", 
                         "description": "Color channels are almost identical, which is common in some AI synthesis models but rare in natural light."})

    return artifacts

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["file"]
    filename = file.filename
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    file_type = get_file_type(filename)

    if file_type == "image":
        label, confidence = predict_image(filepath)
        
        # Real-world artifact analysis for deeper verification
        artifacts = []
        error_msg = None
        if label == "No Face Found":
            error_msg = "Please upload a clear photo of your face. We currently focus on specialized facial feature analysis for the highest possible accuracy."
            label = "Unknown"
        elif label == "AI_Generated" or label == "Deepfake":
            artifacts = generate_ai_artifacts(filepath)
            
        return render_template("result_ai_image.html", prediction=label, confidence=f"{confidence:.1%}", image=filename, file_type="image", artifacts=artifacts, error_msg=error_msg)

    return "Unsupported file type. Please upload an image (JPG, PNG, or WEBP)."

if __name__ == "__main__":
    app.run(debug=True)