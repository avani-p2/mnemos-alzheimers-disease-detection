from flask import Flask, render_template, request
import joblib
import numpy as np
import os

# MRI imports
from mri_module.predict import predict_mri_image

# -----------------------------
# Initialize Flask app
# -----------------------------
app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# -----------------------------
# Load CSF Ensemble Model
# -----------------------------
csf_model = joblib.load(os.path.join(BASE_DIR, "alzheimers_detection", "ensemble_model_web.pkl"))
csf_scaler = joblib.load(os.path.join(BASE_DIR, "alzheimers_detection", "scaler_web.pkl"))

# -----------------------------
# Home Page
# -----------------------------
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/features")
def features():
    return render_template("features.html")

# -----------------------------
# Module 1: CSF / Cognitive Prediction
# -----------------------------
@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("index.html")

    try:
        feature_names = [
            "MMSE", "ADAS13", "CDRSB", "FAQ_bl",
            "AGE", "Hippocampus", "Ventricles", "WholeBrain"
        ]

        features = [float(request.form[name]) for name in feature_names]
        input_values = dict(zip(feature_names, features))

        final_input = np.array(features).reshape(1, -1)
        scaled_input = csf_scaler.transform(final_input)

        pred = csf_model.predict(scaled_input)

        if hasattr(csf_model, "predict_proba"):
            probs = csf_model.predict_proba(scaled_input)
            confidence = round(np.max(probs) * 100, 2)
        else:
            confidence = None

        diagnosis_map = {
            "Non Demented": "🧠 Non Demented (Healthy Cognitive Function)",
            "Very mild Dementia": "🩺 Very Mild Dementia (Early Signs Detected)",
            "Mild Dementia": "⚠️ Mild Dementia (Monitor Cognitive Decline)",
            "Moderate Dementia": "🚨 Moderate Dementia (Significant Cognitive Impairment)"
        }

        readable_result = diagnosis_map.get(str(pred[0]), "Unknown")

        if confidence:
            result_text = f"{readable_result}<br>Confidence: {confidence}%"
        else:
            result_text = readable_result

        return render_template(
            "result.html",
            prediction_text=result_text,
            feature_analysis=input_values
        )

    except Exception as e:
        return render_template(
            "result.html",
            prediction_text=f"Error occurred: {e}",
            feature_analysis={}
        )

# -----------------------------
# Module 2: MRI CNN Prediction
# -----------------------------
@app.route("/mri-predict", methods=["POST"])
def mri_predict():
    try:
        file = request.files["mri_file"]

        upload_path = os.path.join(BASE_DIR, "mri_subset", file.filename)
        file.save(upload_path)

        score = predict_mri_image(upload_path)
        confidence = round(score * 100, 2)

        if score >= 0.5:
            prediction = "🧠 Alzheimer’s Detected"
        else:
            prediction = "✅ Normal (No Alzheimer’s detected)"

        return render_template(
            "home.html",
            mri_prediction=prediction,
            mri_confidence=confidence
        )

    except Exception as e:
        return render_template(
            "home.html",
            mri_prediction=f"Error: {e}",
            mri_confidence=""
        )

# -----------------------------
# Run App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=False)
