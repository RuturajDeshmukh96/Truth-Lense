import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras import layers, models, optimizers
import os

# FAST BUT ROBUST CONFIG
IMG_SIZE = 224
BATCH_SIZE = 32
COMBINED_PATH = "dataset_combined"

# Train on a smaller but balanced subset for SPEED (about 2000 images total)
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=15,
    brightness_range=[0.7, 1.3], # Handle varied lighting
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.1 # Small validation for speed
)

train_gen = train_datagen.flow_from_directory(
    os.path.join(COMBINED_PATH, "train"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training",
    shuffle=True
)

# Limit to 64 batches (approx 2000 images) per epoch for speed
steps_per_epoch = min(64, train_gen.samples // BATCH_SIZE)

# Build InceptionV3
base_model = InceptionV3(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer=optimizers.Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])

# Train Fast
print("\n>>> FAST TRAINING: Calibrating for camera noise & diversity...")
model.fit(train_gen, steps_per_epoch=steps_per_epoch, epochs=3)

# Save
os.makedirs("model", exist_ok=True)
model.save("model/robust_face_model.keras")

print("\n[SUCCESS] Ready to run with Robust Mode!")
