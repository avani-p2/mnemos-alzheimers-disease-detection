import pandas as pd
import os

# Path to your TADPOLE dataset Excel file
tadpole_path = r"C:\Users\PRIYA PAYASI\OneDrive\Desktop\majorproject\all datasets\tadpole dataset - csf biomarkers\TADPOLE_D1_D2.csv"


# Load dataset
df = pd.read_csv(tadpole_path)
print("✅ TADPOLE dataset loaded!")
print("Shape before filtering:", df.shape)

# Select the most relevant cognitive and biomarker columns
selected_cols = [
    'AGE', 'PTGENDER', 'PTEDUCAT', 'APOE4',
    'CDRSB', 'ADAS11', 'ADAS13', 'MMSE',
    'RAVLT_immediate', 'RAVLT_learning', 'RAVLT_forgetting', 'RAVLT_perc_forgetting',
    'FAQ_bl', 'Ventricles', 'Hippocampus', 'WholeBrain', 'Entorhinal', 'Fusiform', 'MidTemp', 'ICV',
    'DX'  # Diagnosis label
]

# Keep only the columns that exist in your Excel file
selected_cols = [col for col in selected_cols if col in df.columns]
df_selected = df[selected_cols]

print("✅ Selected columns for analysis:")
print(df_selected.columns.tolist())

# Handle missing data
df_selected = df_selected.dropna(thresh=int(0.7 * len(df_selected.columns)))  # drop rows with >30% NaNs
df_selected = df_selected.fillna(df_selected.mean(numeric_only=True))

# Encode categorical values (like Gender, DX)
df_selected['PTGENDER'] = df_selected['PTGENDER'].map({'Male': 1, 'Female': 0})
if 'DX' in df_selected.columns:
    df_selected['DX'] = df_selected['DX'].replace({
        'CN': 0,          # Cognitively Normal
        'NL': 0,          # Normal Label
        'MCI': 1,         # Mild Cognitive Impairment
        'Dementia': 2,    # Dementia
        'AD': 2           # Alzheimer’s Disease
    })

# Save the cleaned dataset
save_path = r"C:\Users\PRIYA PAYASI\OneDrive\Desktop\majorproject\alzheimers_detection\csf_features.csv"
df_selected.to_csv(save_path, index=False)

print("✅ CSF features processed successfully!")
print("Shape after cleaning:", df_selected.shape)
print(f"✅ Saved to {save_path}")
