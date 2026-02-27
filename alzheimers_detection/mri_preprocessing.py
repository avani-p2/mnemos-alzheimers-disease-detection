import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from skimage.feature import graycomatrix, graycoprops
from tqdm import tqdm

# Path to your MRI dataset folder
data_dir = r"C:\Users\PRIYA PAYASI\OneDrive\Desktop\majorproject\all datasets\mri dataset\Data"

# Correct folder names
classes = ["Mild Dementia", "Moderate Dementia", "Non Demented", "Very mild Dementia"]

# Lists to store extracted features and labels
features = []
labels = []

img_size = 128  # resize all images to 128x128

def extract_texture_features(image):
    """Extract simple statistical and texture features from MRI image."""
    mean_intensity = np.mean(image)
    std_intensity = np.std(image)
    min_intensity = np.min(image)
    max_intensity = np.max(image)

    # Compute GLCM (Gray-Level Co-occurrence Matrix) features for texture
    glcm = graycomatrix((image * 255).astype('uint8'), distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]

    return [mean_intensity, std_intensity, min_intensity, max_intensity, contrast, homogeneity, energy, correlation]

# Load images and extract features
for idx, cls in enumerate(classes):
    folder = os.path.join(data_dir, cls)
    if not os.path.isdir(folder):
        continue
    print(f"Processing folder: {cls}")
    for file in tqdm(os.listdir(folder)):
        file_path = os.path.join(folder, file)
        try:
            img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (img_size, img_size))
            img = img / 255.0  # normalize
            feats = extract_texture_features(img)
            features.append(feats)
            labels.append(cls)
        except:
            pass  # skip unreadable images

# Convert to DataFrame
columns = ["mean_intensity", "std_intensity", "min_intensity", "max_intensity",
           "contrast", "homogeneity", "energy", "correlation"]

df = pd.DataFrame(features, columns=columns)
df["diagnosis"] = labels

print("✅ MRI features extracted!")
print("Shape:", df.shape)
print(df.head())

# Save the MRI features for merging later
save_path = r"C:\Users\PRIYA PAYASI\OneDrive\Desktop\majorproject\alzheimers_detection\mri_features.csv"
df.to_csv(save_path, index=False)
print(f"✅ Saved MRI features to {save_path}")
