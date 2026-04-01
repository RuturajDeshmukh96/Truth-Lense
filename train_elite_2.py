import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras import layers, models, optimizers
import os
import json

# ELITE 2.0: HYPER-PRECISION DEEPFAKE SCAN
IMG_SIZE = 256 # Higher resolution for artifacts
BATCH_SIZE = 32
DATA_DIR = "dataset_3way"    

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True,
    validation_split=0.2 # More validation for robustness
)

# Load full dataset for Elite 2.0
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

# Build DenseNet121 Model (Powerful skip-connections for artifact detection)
base_model = DenseNet121(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False

# Elite Head
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(3, activation='softmax')
])

model.compile(optimizer=optimizers.Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])

print("\n>>> STARTING ELITE 2.0 SPRINT (DenseNet Fine-Tuning)...")
# Short epochs but intense focus on deepfake (1_Deepfake)
model.fit(train_gen, validation_data=val_gen, steps_per_epoch=max(1, train_gen.samples // BATCH_SIZE // 2), epochs=5)

# Fast Finetune
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(optimizer=optimizers.Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_gen, validation_data=val_gen, steps_per_epoch=max(1, train_gen.samples // BATCH_SIZE // 2), epochs=5)

# Final Save
model.save("model/triple_threat_model.keras")
print("\n[SUCCESS] Elite 2.0 Model Deployed!")
