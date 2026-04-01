import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras import layers, models, optimizers
import os
import json

# ELITE CONFIG: AI vs Deepfake vs Real (High Precision)
IMG_SIZE = 224
BATCH_SIZE = 32
DATA_DIR = "dataset_3way"

# Advanced Augmentation for Deepfakes
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    brightness_range=[0.7, 1.3],
    horizontal_flip=True,
    validation_split=0.15
)

train_gen = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

val_gen = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

# Build Elite EfficientNet Model
base_model = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(3, activation='softmax')
])

# Use a slightly more aggressive learning rate for deepfake pattern recognition
model.compile(
    optimizer=optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n>>> STARTING ELITE CALIBRATION (AI vs Deepfake vs Real)...")
steps_per_epoch = min(64, train_gen.samples // BATCH_SIZE) # Limit to 64 per epoch for speed (2k images)

# Phase 1: Top layers
model.fit(train_gen, validation_data=val_gen, steps_per_epoch=steps_per_epoch, epochs=5)

# Phase 2: Fine-tuning
print("\n>>> PHASE 2: Unfreezing Elite features...")
base_model.trainable = True
# Only unfreeze last 20 layers for safety/speed
for layer in base_model.layers[:-20]:
    layer.trainable = False

model.compile(optimizer=optimizers.Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_gen, validation_data=val_gen, steps_per_epoch=steps_per_epoch, epochs=5)

# Save
model.save("model/triple_threat_model.keras")
print("\n[SUCCESS] Elite Model Deployed!")
