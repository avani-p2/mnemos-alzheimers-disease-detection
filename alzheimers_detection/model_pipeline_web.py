import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
import joblib

print("🚀 Training lightweight model for web interface...\n")

# --- Load datasets ---
mri_path = r"C:\Users\PRIYA PAYASI\OneDrive\Desktop\majorproject\alzheimers_detection\mri_features.csv"
csf_path = r"C:\Users\PRIYA PAYASI\OneDrive\Desktop\majorproject\alzheimers_detection\csf_features.csv"

mri_df = pd.read_csv(mri_path)
csf_df = pd.read_csv(csf_path)

print("Loaded MRI:", mri_df.shape, "CSF:", csf_df.shape)

# --- Balance MRI and CSF using class-based sampling ---
min_class_count = mri_df['diagnosis'].value_counts().min()
balanced_mri = mri_df.groupby('diagnosis', group_keys=False).apply(
    lambda x: x.sample(n=min_class_count, random_state=42)
)
balanced_mri = balanced_mri.reset_index(drop=True)

# Match number of CSF samples
csf_df = csf_df.sample(n=len(balanced_mri), random_state=42).reset_index(drop=True)

print(f"After balancing -> MRI: {balanced_mri.shape}, CSF: {csf_df.shape}")

# --- Feature selection for lightweight model ---
selected_features = ['MMSE', 'ADAS13', 'CDRSB', 'FAQ_bl', 'AGE',
                     'Hippocampus', 'Ventricles', 'WholeBrain']

X = csf_df[selected_features]
y = balanced_mri['diagnosis']

print("✅ Using features:", selected_features)
print("✅ Label classes:", y.unique())

# --- Preprocessing ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- Split data ---
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# --- Models ---
models = [
    ('KNN', KNeighborsClassifier(n_neighbors=5)),
    ('RF', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('DT', DecisionTreeClassifier(random_state=42)),
    ('ADA', AdaBoostClassifier(random_state=42)),
    ('LR', LogisticRegression(max_iter=1000))
]

# --- Ensemble ---
ensemble = VotingClassifier(estimators=models, voting='hard')
ensemble.fit(X_train, y_train)

# --- Evaluate ---
y_pred = ensemble.predict(X_test)
print("\n✅ Ensemble Model Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# --- Save model ---
joblib.dump(ensemble, "ensemble_model_web.pkl")
joblib.dump(scaler, "scaler_web.pkl")
print("\n✅ Web model and scaler saved successfully!")
