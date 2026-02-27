import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
import joblib

print("🚀 Starting Alzheimer’s Detection Pipeline...\n")

# Paths to your data
mri_path = r"C:\Users\PRIYA PAYASI\OneDrive\Desktop\majorproject\alzheimers_detection\mri_features.csv"
csf_path = r"C:\Users\PRIYA PAYASI\OneDrive\Desktop\majorproject\alzheimers_detection\csf_features.csv"

# Load datasets
mri_df = pd.read_csv(mri_path)
csf_df = pd.read_csv(csf_path)

print(f"✅ MRI Data Loaded: {mri_df.shape}")
print(f"✅ CSF Data Loaded: {csf_df.shape}")

# Check diagnosis distribution before balancing
print("\n🧠 Class distribution before balancing:")
print(mri_df['diagnosis'].value_counts())

# Balance the MRI data (equal samples per class)
min_class_size = mri_df['diagnosis'].value_counts().min()
mri_df = (
    mri_df.groupby('diagnosis')
    .sample(n=min_class_size, random_state=42)
    .reset_index(drop=True)
)

print("\n✅ Balanced Class Distribution:")
print(mri_df['diagnosis'].value_counts())

# Align row counts with CSF data
min_len = min(len(mri_df), len(csf_df))
mri_df = mri_df.iloc[:min_len].reset_index(drop=True)
csf_df = csf_df.iloc[:min_len].reset_index(drop=True)

# Merge MRI + CSF data (excluding duplicate labels)
merged = pd.concat(
    [mri_df.drop(columns=['diagnosis'], errors='ignore'),
     csf_df.drop(columns=['DX'], errors='ignore')],
    axis=1
)

# Encode target labels numerically
y = mri_df['diagnosis'].astype('category').cat.codes

print(f"\n✅ Merged Data Shape: {merged.shape}")

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(merged)

# Feature selection (NCA-F approximation using mutual info)
selector = SelectKBest(mutual_info_classif, k=20)
X_selected = selector.fit_transform(X_scaled, y)

print(f"✅ Features selected: {X_selected.shape[1]}")

# Split into training/testing
X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y, test_size=0.2, random_state=42, stratify=y
)

# Define base learners
models = [
    ('KNN', KNeighborsClassifier(n_neighbors=5)),
    ('RF', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('DT', DecisionTreeClassifier(random_state=42)),
    ('ADA', AdaBoostClassifier(random_state=42)),
    ('XGB', XGBClassifier(eval_metric='mlogloss', base_score=0.5, random_state=42)),
    ('NB', GaussianNB()),
    ('LR', LogisticRegression(max_iter=1000))
]

# Voting-based ensemble
ensemble = VotingClassifier(estimators=models, voting='hard')

print("\n⚙️ Training Ensemble Model... (this may take a few minutes)")
ensemble.fit(X_train, y_train)

# Predictions
y_pred = ensemble.predict(X_test)

# Evaluation
print("\n✅ Ensemble Model Evaluation:")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save the trained model and scaler
joblib.dump(ensemble, "ensemble_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\n💾 Model and scaler saved successfully!")
print("🎯 Alzheimer’s detection model training complete.")
