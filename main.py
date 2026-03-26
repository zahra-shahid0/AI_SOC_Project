import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# NSL-KDD standard column names (41 features + label + difficulty_level)
COLUMN_NAMES = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
    "difficulty_level",
]


def load_nsl_kdd(path: str) -> pd.DataFrame:
    """
    Load NSL-KDD dataset from text file with flexible delimiter handling.
    Supports comma-separated or whitespace-separated format.
    """
    # First attempt: comma-delimited (typical for KDDTrain+.txt)
    df = pd.read_csv(path, header=None, sep=r"\s*,\s*", engine="python")

    # If parsing did not split into expected columns, try whitespace delimiter
    if df.shape[1] == 1:
        df = pd.read_csv(path, header=None, sep=r"\s+", engine="python")

    if df.shape[1] != len(COLUMN_NAMES):
        raise ValueError(
            f"Unexpected number of columns: {df.shape[1]}. "
            f"Expected {len(COLUMN_NAMES)} columns for NSL-KDD."
        )

    df.columns = COLUMN_NAMES
    return df


def preprocess_data(df: pd.DataFrame):
    """
    Preprocess NSL-KDD dataset:
    - Label-encode categorical features
    - Label-encode target column
    - Drop difficulty_level
    - Split into train/test sets
    """
    processed_df = df.copy()
    categorical_columns = ["protocol_type", "service", "flag"]

    # Convert to binary target BEFORE target encoding.
    processed_df["label"] = processed_df["label"].apply(
        lambda x: "normal" if str(x).strip().lower() == "normal" else "attack"
    )

    y_binary = processed_df["label"]
    X_raw = processed_df.drop(columns=["label", "difficulty_level"])

    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X_raw, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )

    # Fit feature encoders ONLY on training split, then transform train/test.
    feature_encoders = {}
    X_train = X_train_raw.copy()
    X_test = X_test_raw.copy()
    for col in categorical_columns:
        encoder = LabelEncoder()
        encoder.fit(X_train[col])
        X_train[col] = encoder.transform(X_train[col])

        known_values = set(encoder.classes_)
        X_test[col] = X_test[col].apply(
            lambda v: int(encoder.transform([v])[0]) if v in known_values else -1
        )
        feature_encoders[col] = encoder

    target_encoder = LabelEncoder()
    y_train = pd.Series(target_encoder.fit_transform(y_train_raw), index=y_train_raw.index)
    y_test = pd.Series(target_encoder.transform(y_test_raw), index=y_test_raw.index)
    y = pd.Series(target_encoder.transform(y_binary), index=y_binary.index)

    # Encoded full feature matrix (for logging/inspection only).
    X = pd.concat([X_train, X_test], axis=0).loc[X_raw.index]

    return (
        X,
        y,
        X_train,
        X_test,
        y_train,
        y_test,
        feature_encoders,
        target_encoder,
        X_train_raw,
        X_test_raw,
        y_train_raw,
        y_test_raw,
    )


def save_artifacts(model, feature_encoders, target_encoder):
    """Save model and encoders to disk."""
    joblib.dump(model, "model.pkl")
    joblib.dump(feature_encoders, "encoders.pkl")
    joblib.dump(target_encoder, "target_encoder.pkl")


def analyze_class_distribution(df: pd.DataFrame):
    """Print class distribution for normal vs attack before training."""
    binary_labels = df["label"].apply(
        lambda x: "normal" if str(x).strip().lower() == "normal" else "attack"
    )
    distribution = binary_labels.value_counts()
    percentages = binary_labels.value_counts(normalize=True) * 100

    print("\nClass distribution (normal vs attack):")
    print(distribution)
    print("\nClass percentages:")
    print(percentages.round(2).astype(str) + "%")


def load_artifacts():
    """Load model and encoders from disk."""
    model = joblib.load("model.pkl")
    feature_encoders = joblib.load("encoders.pkl")
    target_encoder = joblib.load("target_encoder.pkl")
    return model, feature_encoders, target_encoder


def test_known_attack_samples(raw_df, model, feature_encoders, target_encoder, sample_count=5):
    """Sanity-check predictions on known attack rows from the dataset."""
    binary_labels = raw_df["label"].apply(
        lambda x: "normal" if str(x).strip().lower() == "normal" else "attack"
    )
    attack_rows = raw_df.loc[binary_labels == "attack"].head(sample_count)
    if attack_rows.empty:
        print("\nNo attack samples found for sanity check.")
        return

    attack_features = attack_rows.drop(columns=["label", "difficulty_level"])
    predictions = []
    for _, row in attack_features.iterrows():
        predicted = predict_single(row.to_dict(), model, feature_encoders, target_encoder)
        predictions.append(predicted)

    attack_hits = sum(pred == "attack" for pred in predictions)
    print(f"\nKnown attack sample check ({sample_count} rows):")
    print(f"Predicted as attack: {attack_hits}/{sample_count}")
    print(f"Predictions: {predictions}")


def predict_single(input_row, model, feature_encoders, target_encoder):
    """
    Predict a single NSL-KDD sample.
    Accepts either a dictionary or a single-row DataFrame.
    """
    if isinstance(input_row, dict):
        sample = pd.DataFrame([input_row])
    elif isinstance(input_row, pd.DataFrame):
        sample = input_row.copy()
    else:
        raise TypeError("input_row must be a dictionary or a pandas DataFrame.")

    for col in ["protocol_type", "service", "flag"]:
        if col not in sample.columns:
            raise ValueError(f"Missing required column for prediction: {col}")

        value = sample.iloc[0][col]
        encoder = feature_encoders[col]

        # If input is already encoded numeric, keep it as-is; otherwise encode it.
        if pd.api.types.is_numeric_dtype(sample[col]):
            continue
        if value in encoder.classes_:
            sample[col] = encoder.transform(sample[col])
        else:
            raise ValueError(
                f"Unknown category '{value}' for column '{col}'. "
                "Cannot encode with saved encoder."
            )

    predicted_numeric = model.predict(sample)[0]
    predicted_label = target_encoder.inverse_transform([predicted_numeric])[0]
    return predicted_label


if __name__ == "__main__":
    dataset_path = "KDDTrain+.txt"
    data = load_nsl_kdd(dataset_path)

    print("First 5 rows:")
    print(data.head())

    print("\nColumn names:")
    print(list(data.columns))

    print("\nShape of dataset:")
    print(data.shape)
    analyze_class_distribution(data)

    (
        X,
        y,
        X_train,
        X_test,
        y_train,
        y_test,
        feature_encoders,
        target_encoder,
        X_train_raw,
        X_test_raw,
        y_train_raw,
        y_test_raw,
    ) = preprocess_data(data)

    print("\nPreprocessing completed.")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print("\nBinary label distribution in train split:")
    print(y_train_raw.value_counts())
    print("\nBinary label distribution in test split:")
    print(y_test_raw.value_counts())

    print("\nTraining model...")
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    print("Model trained successfully")
    save_artifacts(model, feature_encoders, target_encoder)
    print("Artifacts saved: model.pkl, encoders.pkl, target_encoder.pkl")

    print("\nEvaluating model...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    label_names = list(target_encoder.classes_)

    print(f"Accuracy score: {accuracy:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=label_names))
    print(f"Confusion matrix (label order: {label_names}):")
    print(confusion_matrix(y_test, y_pred))
    test_known_attack_samples(
        data, model, feature_encoders, target_encoder, sample_count=5
    )

    loaded_model, loaded_encoders, loaded_target_encoder = load_artifacts()
    sample_row = X_test.iloc[[0]]
    predicted_label = predict_single(
        sample_row, loaded_model, loaded_encoders, loaded_target_encoder
    )
    actual_label = loaded_target_encoder.inverse_transform([y_test.iloc[0]])[0]
    print("\nSingle sample prediction test:")
    print(f"Predicted label: {predicted_label}")
    print(f"Actual label: {actual_label}")
