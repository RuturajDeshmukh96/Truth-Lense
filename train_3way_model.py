import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras import layers, models, optimizers
import os
import json

# 3-WAY CONFIG: AI vs Deepfake vs Real
IMG_SIZE = 224
BATCH_SIZE = 32
DATA_DIR = "dataset_3way"

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    brightness_range=[0.6, 1.4], # Widened for webcam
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

# Build Model
base_model = InceptionV3(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    layers.Dense(256, activation='relu'),
    layers.Dense(3, activation='softmax') # 3 classes
])

model.compile(
    optimizer=optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n>>> STARTING 3-WAY CALIBRATION (AI vs Deepfake vs Real)...")
# Using only 50 steps per epoch for fast results
model.fit(train_gen, validation_data=val_gen, steps_per_epoch=max(1, train_gen.samples // BATCH_SIZE // 4), epochs=5)

# Unfreeze and fine-tune for robustness
base_model.trainable = True
for layer in base_model.layers[:-15]:
    layer.trainable = False

model.compile(optimizer=optimizers.Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_gen, validation_data=val_gen, steps_per_epoch=max(1, train_gen.samples // BATCH_SIZE // 4), epochs=5)

# Save
os.makedirs("model", exist_ok=True)
model.save("model/triple_threat_model.keras")

# Save labels
with open("model/triple_labels.json", "w") as f:
    json.dump(train_gen.class_indices, f)

print("\n[SUCCESS] Triple Threat Model saved!")
