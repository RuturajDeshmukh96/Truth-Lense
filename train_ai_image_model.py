"""
Training script for AI Image Detection Model
Detects AI-generated images (Stable Diffusion, DALL-E, Midjourney, etc.) vs Real photos.

Dataset structure expected:
    dataset_ai/
    ├── train/
    │   ├── AI_Generated/    (AI-generated images)
    │   └── Real/            (Real photographs)
    └── test/
        ├── AI_Generated/
        └── Real/
"""

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import json
import os

# ============================================================
# SETTINGS
# ============================================================
IMG_SIZE = 224      # Larger than face model for better detail capture
BATCH_SIZE = 32
DATASET_DIR = "dataset_ai"

# Verify dataset exists
if not os.path.exists(os.path.join(DATASET_DIR, "train")):
    print(f"\n[ERROR] Dataset not found at '{DATASET_DIR}/train/'")
    print("Expected structure:")
    print(f"  {DATASET_DIR}/")
    print(f"    ├── train/")
    print(f"    │   ├── AI_Generated/   (AI-generated images)")
    print(f"    │   └── Real/           (Real photographs)")
    print(f"    └── test/")
    print(f"        ├── AI_Generated/")
    print(f"        └── Real/")
    exit(1)

# ============================================================
# DATA GENERATORS
# ============================================================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    zoom_range=0.15,
    horizontal_flip=True,
    vertical_flip=False,
    width_shift_range=0.1,
    height_shift_range=0.1,
    brightness_range=[0.8, 1.2],
    validation_split=0.15
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

print("\n>>> Loading training data...")
train = train_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, "train"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training",
    shuffle=True
)

print(">>> Loading validation data...")
val = train_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, "train"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation",
    shuffle=False
)

# Save class indices
os.makedirs("model", exist_ok=True)
with open("model/ai_image_class_indices.json", "w") as f:
    json.dump(train.class_indices, f)
    print(f"\n[INFO] Class indices: {train.class_indices}")

# ============================================================
# BUILD MODEL
# MobileNetV2 backbone + deeper classification head
# Optimized for detecting AI generation artifacts
# ============================================================
print("\n>>> Building model...")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# PHASE 1: Freeze base, train head
base_model.trainable = False

x = base_model.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(512, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.2)(x)
output = layers.Dense(1, activation="sigmoid")(x)

model = models.Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Callbacks
callbacks_phase1 = [
    EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1),
    ModelCheckpoint("model/ai_image_best_phase1.keras", monitor="val_accuracy", save_best_only=True)
]

print("\n" + "=" * 60)
print(">>> PHASE 1: Training Classification Head")
print("=" * 60)
model.fit(train, validation_data=val, epochs=15, callbacks=callbacks_phase1)

# ============================================================
# PHASE 2: Fine-tune top layers of base model
# ============================================================
base_model.trainable = True
# Unfreeze last 30 layers for better feature extraction
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

callbacks_phase2 = [
    EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1),
    ModelCheckpoint("model/ai_image_best_phase2.keras", monitor="val_accuracy", save_best_only=True)
]

print("\n" + "=" * 60)
print(">>> PHASE 2: Fine-Tuning Base Model (Top 30 layers)")
print("=" * 60)
model.fit(train, validation_data=val, epochs=15, callbacks=callbacks_phase2)

# ============================================================
# PHASE 3: Deep fine-tuning with very low learning rate
# ============================================================
for layer in base_model.layers[:-50]:
    layer.trainable = False
for layer in base_model.layers[-50:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

callbacks_phase3 = [
    EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-8, verbose=1),
    ModelCheckpoint("model/ai_image_best_phase3.keras", monitor="val_accuracy", save_best_only=True)
]

print("\n" + "=" * 60)
print(">>> PHASE 3: Deep Fine-Tuning (Top 50 layers)")
print("=" * 60)
model.fit(train, validation_data=val, epochs=10, callbacks=callbacks_phase3)

# ============================================================
# FINAL SAVE
# ============================================================
model.save("model/ai_image_model.keras")
print("\n" + "=" * 60)
print("[SUCCESS] AI Image Detection model saved to model/ai_image_model.keras")
print("=" * 60)

# ============================================================
# EVALUATE ON TEST SET (if available)
# ============================================================
test_dir = os.path.join(DATASET_DIR, "test")
if os.path.exists(test_dir):
    print("\n>>> Evaluating on test set...")
    test_gen = test_datagen.flow_from_directory(
        test_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=False
    )
    results = model.evaluate(test_gen, verbose=1)
    print(f"\n[TEST RESULTS] Loss: {results[0]:.4f}, Accuracy: {results[1]:.4f}")
else:
    print(f"\n[INFO] No test directory found at '{test_dir}', skipping evaluation.")
