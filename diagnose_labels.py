import os
from model.predict import predict_image

fake_dir = 'dataset_combined/train/Fake'
real_dir = 'dataset_combined/train/Real'

def test_dir(name, path):
    print(f"\n--- Testing {name} samples ---")
    if os.path.exists(path):
        files = [f for f in os.listdir(path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:10]
        if not files:
            print(f"No images found in {path}")
        for f in files:
            label, conf = predict_image(os.path.join(path, f))
            print(f"{f}: {label} ({conf:.2%})")
    else:
        print(f"Directory {path} not found")

test_dir("FAKE", fake_dir)
test_dir("REAL", real_dir)
