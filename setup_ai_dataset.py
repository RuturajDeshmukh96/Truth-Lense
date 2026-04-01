"""
Download and prepare dataset for AI Image Detection.

This script helps you set up the dataset_ai/ directory structure
and provides instructions for populating it with data.

Dataset structure:
    dataset_ai/
    ├── train/
    │   ├── AI_Generated/    (AI-generated images)
    │   └── Real/            (Real photographs)
    └── test/
        ├── AI_Generated/
        └── Real/

Popular Data Sources:
1. CIFAKE Dataset (Kaggle) - 120K images, perfectly balanced
   https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images

2. AI-Generated vs Real Images (Kaggle)
   https://www.kaggle.com/datasets/cashutosh/ai-generated-vs-real-images

3. Generate your own AI images using:
   - Stable Diffusion (local or online)
   - DALL-E (API)
   - Midjourney (Discord)
"""

import os
import shutil

DATASET_DIR = "dataset_ai"


def create_directory_structure():
    """Create the required directory structure."""
    dirs = [
        os.path.join(DATASET_DIR, "train", "AI_Generated"),
        os.path.join(DATASET_DIR, "train", "Real"),
        os.path.join(DATASET_DIR, "test", "AI_Generated"),
        os.path.join(DATASET_DIR, "test", "Real"),
    ]

    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"  ✅ Created: {d}")


def check_dataset_stats():
    """Check how many images are in each directory."""
    print("\n📊 Dataset Statistics:")
    print("-" * 50)

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    total = 0

    for split in ["train", "test"]:
        for category in ["AI_Generated", "Real"]:
            path = os.path.join(DATASET_DIR, split, category)
            if os.path.exists(path):
                count = sum(
                    1 for f in os.listdir(path)
                    if os.path.splitext(f)[1].lower() in IMAGE_EXTS
                )
                total += count
                status = "✅" if count > 0 else "⚠️"
                print(f"  {status} {split}/{category}: {count} images")
            else:
                print(f"  ❌ {split}/{category}: directory not found")

    print("-" * 50)
    print(f"  Total: {total} images")

    if total == 0:
        print("\n⚠️  No images found! Please add images to the dataset directories.")
        print("   See the instructions above for data sources.")
    elif total < 200:
        print("\n⚠️  Very few images. For good accuracy, aim for 1000+ per category.")
    else:
        print("\n✅ Dataset looks ready for training!")


def convert_cifake_structure(cifake_path):
    """
    Convert CIFAKE dataset structure to our format.
    CIFAKE has: train/REAL, train/FAKE, test/REAL, test/FAKE
    We need:    train/Real, train/AI_Generated, test/Real, test/AI_Generated
    """
    if not os.path.exists(cifake_path):
        print(f"❌ CIFAKE path not found: {cifake_path}")
        return

    mappings = {
        "REAL": "Real",
        "FAKE": "AI_Generated",
    }

    for split in ["train", "test"]:
        for src_name, dst_name in mappings.items():
            src = os.path.join(cifake_path, split, src_name)
            dst = os.path.join(DATASET_DIR, split, dst_name)

            if os.path.exists(src):
                os.makedirs(dst, exist_ok=True)
                files = [f for f in os.listdir(src) if not f.startswith('.')]
                print(f"  Copying {len(files)} files: {src} → {dst}")
                for f in files:
                    shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
            else:
                print(f"  ⚠️ Source not found: {src}")


if __name__ == "__main__":
    print("=" * 60)
    print("🤖 TruthLens AI - AI Image Dataset Setup")
    print("=" * 60)

    print("\n📁 Creating directory structure...")
    create_directory_structure()

    check_dataset_stats()

    print("\n" + "=" * 60)
    print("📋 NEXT STEPS:")
    print("=" * 60)
    print("""
1. Download a dataset (recommended: CIFAKE from Kaggle)
   https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images

2. Place images in the correct directories:
   - AI-generated images → dataset_ai/train/AI_Generated/
   - Real photographs    → dataset_ai/train/Real/
   - (Same for test/)

3. If using CIFAKE, you can run this script with --convert flag:
   python setup_ai_dataset.py --convert path/to/cifake

4. Once ready, train the model:
   python train_ai_image_model.py
""")

    # Handle --convert argument
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "--convert":
        cifake_path = sys.argv[2]
        print(f"\n🔄 Converting CIFAKE dataset from: {cifake_path}")
        convert_cifake_structure(cifake_path)
        check_dataset_stats()
