import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# -----------------------
# CONFIG
# -----------------------
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 30

# Robust path handling (VERY IMPORTANT)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "..", "mri_subset")

print("Dataset path:", DATASET_PATH)

# -----------------------
# LOAD DATASET
# -----------------------
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

# Print class names (for sanity check)
print("Class names:", train_ds.class_names)

# -----------------------
# NORMALIZATION
# -----------------------
normalization_layer = tf.keras.layers.Rescaling(1./255)

train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

# -----------------------
# BINARY LABEL MAPPING
# non demented -> 0 (Normal)
# all dementia stages -> 1 (Alzheimer’s)
# -----------------------
# Folder order (alphabetical):
# ['mild dementia', 'moderate dementia', 'non demented', 'very mild dementia']

def binary_label_map(image, label):
    # non demented index = 2 → Normal (0)
    # everything else → Alzheimer’s (1)
    label = tf.where(label == 2, 0, 1)
    return image, label

train_ds = train_ds.map(binary_label_map)
val_ds = val_ds.map(binary_label_map)

# -----------------------
# PERFORMANCE OPTIMIZATION
# -----------------------
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# -----------------------
# CNN MODEL
# -----------------------
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),

    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -----------------------
# CALLBACKS
# -----------------------
early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=5,
    restore_best_weights=True
)

# -----------------------
# TRAIN MODEL
# -----------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop]
)

# -----------------------
# SAVE MODEL
# -----------------------
os.makedirs("model", exist_ok=True)
model.save("model/mri_cnn_model.h5")

print("✅ Model saved to model/mri_cnn_model.h5")
