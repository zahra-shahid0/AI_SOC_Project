import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS


ARTIFACT_FILES = ["model.pkl", "encoders.pkl", "target_encoder.pkl"]
CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]

app = Flask(__name__)
CORS(app)


def load_artifacts():
    """Load model and encoders at startup."""
    missing_files = [file_name for file_name in ARTIFACT_FILES if not os.path.exists(file_name)]
    if missing_files:
        raise FileNotFoundError(
            f"Missing artifact file(s): {', '.join(missing_files)}. "
            "Run training first to generate artifacts."
        )

    model = joblib.load("model.pkl")
    feature_encoders = joblib.load("encoders.pkl")
    target_encoder = joblib.load("target_encoder.pkl")
    return model, feature_encoders, target_encoder


def preprocess_input(input_data, model, feature_encoders):
    """Preprocess one input JSON object into model-ready DataFrame."""
    if not isinstance(input_data, dict):
        raise ValueError("Input must be a JSON object with feature-value pairs.")

    if not hasattr(model, "feature_names_in_"):
        raise ValueError("Loaded model does not expose feature names.")

    expected_columns = list(model.feature_names_in_)
    missing_columns = [col for col in expected_columns if col not in input_data]
    if missing_columns:
        raise ValueError(f"Missing required feature(s): {', '.join(missing_columns)}")

    sample_df = pd.DataFrame([input_data])[expected_columns].copy()

    for col in CATEGORICAL_COLUMNS:
        encoder = feature_encoders.get(col)
        if encoder is None:
            raise ValueError(f"Encoder for column '{col}' is missing.")

        value = sample_df.iloc[0][col]
        if pd.api.types.is_numeric_dtype(sample_df[col]):
            continue
        if value not in encoder.classes_:
            raise ValueError(
                f"Unknown category '{value}' for '{col}'. "
                "Please provide a category seen during training."
            )
        sample_df[col] = encoder.transform(sample_df[col])

    for col in expected_columns:
        if col not in CATEGORICAL_COLUMNS:
            sample_df[col] = pd.to_numeric(sample_df[col], errors="raise")

    return sample_df


def predict_label(input_data):
    """Run preprocessing and prediction, then decode class label."""
    processed_input = preprocess_input(input_data, MODEL, FEATURE_ENCODERS)
    predicted_numeric = MODEL.predict(processed_input)[0]
    predicted_label = TARGET_ENCODER.inverse_transform([predicted_numeric])[0]
    return str(predicted_label)


@app.get("/")
def home():
    return jsonify(
        {
            "message": "Welcome to the NSL-KDD Intrusion Detection API.",
            "endpoint": "POST /predict",
        }
    )


@app.post("/predict")
def predict():
    try:
        data = request.get_json(silent=True)
        if data is None:
            return jsonify({"error": "Invalid or missing JSON body."}), 400

        prediction = predict_label(data)
        return jsonify({"prediction": prediction}), 200
    except ValueError as val_error:
        return jsonify({"error": str(val_error)}), 400
    except Exception as error:
        return jsonify({"error": f"Prediction failed: {error}"}), 500


try:
    MODEL, FEATURE_ENCODERS, TARGET_ENCODER = load_artifacts()
except Exception as startup_error:
    raise RuntimeError(f"Failed to load artifacts at startup: {startup_error}") from startup_error


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
