import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import Xception
from tensorflow.keras.applications.xception import preprocess_input
from tensorflow.keras import layers, models, optimizers
import os
import json

# ============================================================
# SETTINGS: HIGHER RESOLUTION & ROBUST ARCHITECTURE
# ============================================================
IMG_SIZE = 299 # Xception native size
BATCH_SIZE = 16
COMBINED_PATH = "dataset_combined"

# Advanced Augmentation to handle diverse camera qualities (like webcams)
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.15
)

# Load data
train_gen = train_datagen.flow_from_directory(
    os.path.join(COMBINED_PATH, "train"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training"
)

val_gen = train_datagen.flow_from_directory(
    os.path.join(COMBINED_PATH, "train"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation"
)

# Build Robust Xception Model
base_model = Xception(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False # Initial phase

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    # Add noise during training to make model robust to webcam grain
    layers.GaussianNoise(0.1), 
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Train Phase 1: Top layers
print("\n>>> PHASE 1: Training top layers...")
model.fit(train_gen, validation_data=val_gen, epochs=5)

# Train Phase 2: Fine-tuning
print("\n>>> PHASE 2: Fine-tuning base model...")
base_model.trainable = True
# Unfreeze only the last few layers of Xception
for layer in base_model.layers[:-20]:
    layer.trainable = False

model.compile(
    optimizer=optimizers.Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(train_gen, validation_data=val_gen, epochs=10)

# Save the final robust model
os.makedirs("model", exist_ok=True)
model.save("model/robust_face_model.keras")

print("\n[SUCCESS] Robust Face Detection Model saved at model/robust_face_model.keras")
