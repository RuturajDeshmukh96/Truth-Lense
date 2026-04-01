"""
Download AI-generated face images from thispersondoesnotexist.com
and save them to the Fake training folder.

Each request to the site returns a unique AI-generated face.
"""

import requests
import os
import time
import sys

SAVE_DIR = "dataset/train/Fake"
NUM_IMAGES = 100  # Number of AI faces to download
URL = "https://thispersondoesnotexist.com"

os.makedirs(SAVE_DIR, exist_ok=True)

# Count existing files to avoid overwriting
existing = len([f for f in os.listdir(SAVE_DIR) if f.startswith("ai_generated_")])
print(f"Existing AI-generated images in dataset: {existing}")
print(f"Downloading {NUM_IMAGES} new AI-generated face images...\n")

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

downloaded = 0
failed = 0

for i in range(NUM_IMAGES):
    try:
        response = requests.get(URL, headers=headers, timeout=15)

        if response.status_code == 200 and len(response.content) > 5000:
            filename = f"ai_generated_{existing + downloaded + 1:04d}.jpg"
            filepath = os.path.join(SAVE_DIR, filename)

            with open(filepath, "wb") as f:
                f.write(response.content)

            downloaded += 1
            progress = int((downloaded / NUM_IMAGES) * 50)
            bar = "█" * progress + "░" * (50 - progress)
            sys.stdout.write(f"\r[{bar}] {downloaded}/{NUM_IMAGES} downloaded")
            sys.stdout.flush()

            # Small delay to be respectful to the server
            time.sleep(1)
        else:
            failed += 1

    except Exception as e:
        failed += 1
        if failed > 10:
            print(f"\nToo many failures ({failed}). Stopping.")
            break

print(f"\n\nDone!")
print(f"  Successfully downloaded: {downloaded}")
print(f"  Failed: {failed}")
print(f"  Total Fake images now: {len(os.listdir(SAVE_DIR))}")
print(f"\nYou can now retrain the model with: python train_transfer_model.py")
