import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import json
import os
import shutil

# ============================================================
# SETTINGS: MERGING ALL DATASETS (Standard + AI)
# ============================================================
COMBINED_PATH = "dataset_combined"
IMG_SIZE = 160
BATCH_SIZE = 32

# Create a combined directory if it doesn't exist
def create_combined_dataset():
    if os.path.exists(COMBINED_PATH):
        print(f">>> Using existing combined dataset at {COMBINED_PATH}")
        return
    
    print(">>> MERGING DATASETS (Deepfake + AI Generated) into one folder...")
    os.makedirs(os.path.join(COMBINED_PATH, "train/Fake"), exist_ok=True)
    os.makedirs(os.path.join(COMBINED_PATH, "train/Real"), exist_ok=True)

    # Folders to merge
    fake_sources = ["dataset/train/Fake", "dataset_ai/train/AI_Generated"]
    real_sources = ["dataset/train/Real", "dataset_ai/train/Real"]

    # Copy Fakes
    for src in fake_sources:
        if os.path.exists(src):
            print(f"  Copying fakes from {src}...")
            for f in os.listdir(src):
                shutil.copy(os.path.join(src, f), os.path.join(COMBINED_PATH, "train/Fake", f"{os.path.basename(src)}_{f}"))

    # Copy Reals
    for src in real_sources:
        if os.path.exists(src):
            print(f"  Copying reals from {src}...")
            for f in os.listdir(src):
                shutil.copy(os.path.join(src, f), os.path.join(COMBINED_PATH, "train/Real", f"{os.path.basename(src)}_{f}"))

create_combined_dataset()

# Data Generators
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=15,
    horizontal_flip=True,
    validation_split=0.15
)

train = train_datagen.flow_from_directory(
    os.path.join(COMBINED_PATH, "train"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training"
)

val = train_datagen.flow_from_directory(
    os.path.join(COMBINED_PATH, "train"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation"
)

# Save class indices
os.makedirs("model", exist_ok=True)
with open("model/class_indices.json", "w") as f:
    json.dump(train.class_indices, f)

# Build Model (MobileNetV2 with Deep Head)
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False

x = base_model.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(512, activation="relu")(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(256, activation="relu")(x)
output = layers.Dense(1, activation="sigmoid")(x)

model = models.Model(inputs=base_model.input, outputs=output)
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

callbacks = [
    EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
    ModelCheckpoint("model/deepfake_model.keras", monitor="val_accuracy", save_best_only=True)
]

print(f"\n>>> STARTING 'UNIVERSAL' TRAINING (%d images total)" % train.samples)
model.fit(train, validation_data=val, epochs=10, callbacks=callbacks)
model.save("model/deepfake_model.keras")
print("\n[SUCCESS] Universal model saved!")