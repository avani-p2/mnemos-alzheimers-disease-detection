import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# -----------------------
# CONFIG
# -----------------------
IMG_SIZE = 224

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "mri_cnn_model.h5")

# -----------------------
# LOAD MODEL (ONCE)
# -----------------------
model = tf.keras.models.load_model(MODEL_PATH)

# -----------------------
# PREPROCESS IMAGE
# -----------------------
def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# -----------------------
# PREDICTION FUNCTION (USED BY FLASK)
# -----------------------
def predict_mri_image(img_path):
    img = preprocess_image(img_path)
    prediction = model.predict(img)[0][0]   # sigmoid output (0–1)
    return float(prediction)
