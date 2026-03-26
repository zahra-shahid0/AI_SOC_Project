import os
import pickle
import pandas as pd


ARTIFACT_FILES = ["model.pkl", "encoders.pkl", "target_encoder.pkl"]
CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]


def load_artifacts():
    """Load model and encoders from pickle files."""
    missing_files = [file_name for file_name in ARTIFACT_FILES if not os.path.exists(file_name)]
    if missing_files:
        raise FileNotFoundError(
            f"Missing artifact file(s): {', '.join(missing_files)}. "
            "Run main.py first to train and save artifacts."
        )

    with open("model.pkl", "rb") as model_file:
        model = pickle.load(model_file)
    with open("encoders.pkl", "rb") as encoders_file:
        feature_encoders = pickle.load(encoders_file)
    with open("target_encoder.pkl", "rb") as target_encoder_file:
        target_encoder = pickle.load(target_encoder_file)

    return model, feature_encoders, target_encoder


def preprocess_input(input_data, feature_encoders, model):
    """Apply training-time preprocessing to one input sample."""
    sample_df = pd.DataFrame([input_data]) if isinstance(input_data, dict) else input_data.copy()

    for col in CATEGORICAL_COLUMNS:
        if col not in sample_df.columns:
            raise ValueError(f"Missing required categorical column: {col}")

        encoder = feature_encoders[col]
        value = sample_df.iloc[0][col]

        if pd.api.types.is_numeric_dtype(sample_df[col]):
            continue
        if value not in encoder.classes_:
            raise ValueError(
                f"Unknown category '{value}' in column '{col}'. "
                "The value was not seen during training."
            )
        sample_df[col] = encoder.transform(sample_df[col])

    # Align columns with what the model was trained on.
    if hasattr(model, "feature_names_in_"):
        expected_columns = list(model.feature_names_in_)
        missing_columns = [col for col in expected_columns if col not in sample_df.columns]
        if missing_columns:
            raise ValueError(
                f"Missing required feature column(s): {', '.join(missing_columns)}"
            )
        sample_df = sample_df[expected_columns]

    return sample_df


def predict_label(input_data):
    """Load artifacts, preprocess input, predict, and decode label."""
    model, feature_encoders, target_encoder = load_artifacts()
    processed_input = preprocess_input(input_data, feature_encoders, model)
    predicted_numeric = model.predict(processed_input)[0]
    predicted_label = target_encoder.inverse_transform([predicted_numeric])[0]
    return predicted_label


def _parse_numeric_input(feature_name, raw_value):
    """Convert numeric CLI input to int/float."""
    try:
        if any(
            token in feature_name
            for token in ["rate", "diff", "same", "srv_diff_host_rate"]
        ):
            return float(raw_value)
        return int(raw_value)
    except ValueError:
        try:
            return float(raw_value)
        except ValueError as exc:
            raise ValueError(f"Invalid numeric value for '{feature_name}': {raw_value}") from exc


def get_user_input(model, feature_encoders):
    """Prompt user for one sample input in model feature order."""
    if not hasattr(model, "feature_names_in_"):
        raise ValueError("Model does not expose feature names for input prompting.")

    print("\nEnter values for the following features:")
    print("Tip: categorical fields are protocol_type, service, and flag.\n")

    user_sample = {}
    for feature in model.feature_names_in_:
        while True:
            try:
                if feature in CATEGORICAL_COLUMNS:
                    raw = input(f"{feature}: ").strip()
                    if not raw:
                        raise ValueError("Value cannot be empty.")
                    user_sample[feature] = raw
                else:
                    raw = input(f"{feature}: ").strip()
                    user_sample[feature] = _parse_numeric_input(feature, raw)
                break
            except ValueError as val_error:
                print(f"Invalid input: {val_error}. Please try again.")

    return user_sample


if __name__ == "__main__":
    try:
        model, feature_encoders, target_encoder = load_artifacts()
        sample_input = get_user_input(model, feature_encoders)
        processed_input = preprocess_input(sample_input, feature_encoders, model)
        predicted_numeric = model.predict(processed_input)[0]
        prediction = target_encoder.inverse_transform([predicted_numeric])[0]
        print("\nPrediction completed successfully.")
        print(f"Predicted intrusion class: {prediction}")
    except FileNotFoundError as file_error:
        print(f"Artifact loading error: {file_error}")
    except Exception as error:
        print(f"Prediction failed: {error}")
