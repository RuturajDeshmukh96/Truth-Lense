import os
import shutil
import random

def prepare():
    src_base = "dataset"
    dst_base = "dataset_ai"
    
    # Mapping Deepfake dataset to AI dataset
    mapping = {
        "train/Fake": "train/AI_Generated",
        "train/Real": "train/Real",
        "test/Fake": "test/AI_Generated",
        "test/Real": "test/Real"
    }
    
    LIMIT = 500 # Use 500 images per class for a quick start
    
    for src_sub, dst_sub in mapping.items():
        src_dir = os.path.join(src_base, src_sub.replace('/', os.sep))
        dst_dir = os.path.join(dst_base, dst_sub.replace('/', os.sep))
        
        os.makedirs(dst_dir, exist_ok=True)
        
        if not os.path.exists(src_dir):
            print(f"Skipping {src_dir} (not found)")
            continue
            
        files = os.listdir(src_dir)
        random.shuffle(files)
        
        print(f"Copying {min(LIMIT, len(files))} images to {dst_dir}...")
        for f in files[:LIMIT]:
            shutil.copy(os.path.join(src_dir, f), os.path.join(dst_dir, f))

if __name__ == "__main__":
    prepare()
