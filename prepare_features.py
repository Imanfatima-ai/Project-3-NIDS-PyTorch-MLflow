import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder

from src.preprocessing.custom_transformers import SentinelToNaN


# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 2. CONFIGURATION
# ---------------------------------------------------------

TARGET = "Label"
METADATA = "_source_file"
CATEGORICAL_FEATURES = ["Protocol"]

SENTINEL_COLUMNS = [
    "Init Fwd Win Bytes",
    "Init Bwd Win Bytes"
]

FILES = {
    "train": DATA_DIR / "train.parquet",
    "validation": DATA_DIR / "validation.parquet",
    "test": DATA_DIR / "test.parquet"
}


# ---------------------------------------------------------
# 3. LOAD DATASETS
# ---------------------------------------------------------

print("=" * 70)
print("PROJECT 3 - FEATURE PREPROCESSING")
print("=" * 70)

train_df = pd.read_parquet(FILES["train"])
validation_df = pd.read_parquet(FILES["validation"])
test_df = pd.read_parquet(FILES["test"])

print("\nDatasets loaded successfully.")

print("Training records:", f"{len(train_df):,}")
print("Validation records:", f"{len(validation_df):,}")
print("Test records:", f"{len(test_df):,}")


# ---------------------------------------------------------
# 4. SEPARATE FEATURES AND TARGETS
# ---------------------------------------------------------

def separate_features_and_target(df):

    X = df.drop(columns=[TARGET, METADATA]).copy()
    y = df[TARGET].astype(str).copy()

    return X, y


X_train, y_train = separate_features_and_target(train_df)
X_validation, y_validation = separate_features_and_target(validation_df)
X_test, y_test = separate_features_and_target(test_df)


# ---------------------------------------------------------
# 5. IDENTIFY FEATURE TYPES
# ---------------------------------------------------------

numeric_columns = [
    column
    for column in X_train.columns
    if column not in CATEGORICAL_FEATURES
    and pd.api.types.is_numeric_dtype(X_train[column])
]

categorical_columns = CATEGORICAL_FEATURES

print("\nFEATURE CONFIGURATION")
print("-" * 50)

print("Numerical features:", len(numeric_columns))
print("Categorical features:", len(categorical_columns))
print("Excluded metadata:", METADATA)
print("Excluded target:", TARGET)

if "Protocol" not in X_train.columns:
    raise ValueError("Protocol feature is missing.")

if len(numeric_columns) != 76:
    raise ValueError(
        f"Expected 76 numerical features, found {len(numeric_columns)}"
    )


# ---------------------------------------------------------
# 6. BUILD NUMERICAL PREPROCESSING PIPELINE
# ---------------------------------------------------------

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)


# ---------------------------------------------------------
# 7. BUILD CATEGORICAL PREPROCESSING PIPELINE
# ---------------------------------------------------------

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)


# ---------------------------------------------------------
# 8. COMBINE PREPROCESSING PIPELINES
# ---------------------------------------------------------

column_transformer = ColumnTransformer(
    transformers=[
        (
            "numerical",
            numeric_pipeline,
            numeric_columns
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_columns
        )
    ],
    remainder="drop"
)


preprocessor = Pipeline(
    steps=[
        (
            "sentinel_handler",
            SentinelToNaN(
                columns=SENTINEL_COLUMNS,
                sentinel_value=-1
            )
        ),
        (
            "column_transformer",
            column_transformer
        )
    ]
)


# ---------------------------------------------------------
# 9. FIT ON TRAINING DATA ONLY
# ---------------------------------------------------------

print("\nFITTING PREPROCESSOR")
print("-" * 50)

X_train_processed = preprocessor.fit_transform(X_train)

print("Preprocessor fitted using training data only.")


# ---------------------------------------------------------
# 10. TRANSFORM VALIDATION AND TEST DATA
# ---------------------------------------------------------

print("\nTRANSFORMING VALIDATION AND TEST DATA")
print("-" * 50)

X_validation_processed = preprocessor.transform(X_validation)
X_test_processed = preprocessor.transform(X_test)

# Store model inputs as float32 to reduce memory usage.
X_train_processed = np.asarray(
    X_train_processed,
    dtype=np.float32
)

X_validation_processed = np.asarray(
    X_validation_processed,
    dtype=np.float32
)

X_test_processed = np.asarray(
    X_test_processed,
    dtype=np.float32
)


# ---------------------------------------------------------
# 11. ENCODE TARGET LABELS
# ---------------------------------------------------------

print("\nENCODING TARGET LABELS")
print("-" * 50)

label_encoder = LabelEncoder()

y_train_encoded = label_encoder.fit_transform(y_train)
y_validation_encoded = label_encoder.transform(y_validation)
y_test_encoded = label_encoder.transform(y_test)

# PyTorch CrossEntropyLoss expects integer class indices.
y_train_encoded = y_train_encoded.astype(np.int64)
y_validation_encoded = y_validation_encoded.astype(np.int64)
y_test_encoded = y_test_encoded.astype(np.int64)

print("Number of classes:", len(label_encoder.classes_))

print("\nCLASS MAPPING")

for index, class_name in enumerate(label_encoder.classes_):
    print(f"{index:2d} -> {class_name}")


# ---------------------------------------------------------
# 12. VALIDATE TRANSFORMED ARRAYS
# ---------------------------------------------------------

print("\nTRANSFORMED DATA VALIDATION")
print("-" * 50)

arrays = {
    "Train": X_train_processed,
    "Validation": X_validation_processed,
    "Test": X_test_processed
}

for name, array in arrays.items():

    print(f"\n{name}:")
    print("Shape:", array.shape)
    print("Data type:", array.dtype)
    print("Infinite values:", np.isinf(array).sum())
    print("Remaining NaN values:", np.isnan(array).sum())

    if not np.isfinite(array).all():
        raise ValueError(
            f"{name} contains NaN or infinite values."
        )

if not (
    X_train_processed.shape[1]
    == X_validation_processed.shape[1]
    == X_test_processed.shape[1]
):
    raise ValueError("Feature counts do not match across splits.")


# ---------------------------------------------------------
# 13. SAVE TRANSFORMED ARRAYS
# ---------------------------------------------------------

print("\nSAVING TRANSFORMED DATA")
print("-" * 50)

np.save(DATA_DIR / "X_train.npy", X_train_processed)
np.save(DATA_DIR / "X_validation.npy", X_validation_processed)
np.save(DATA_DIR / "X_test.npy", X_test_processed)

np.save(DATA_DIR / "y_train.npy", y_train_encoded)
np.save(DATA_DIR / "y_validation.npy", y_validation_encoded)
np.save(DATA_DIR / "y_test.npy", y_test_encoded)

print("Feature and target arrays saved.")


# ---------------------------------------------------------
# 14. SAVE REUSABLE PREPROCESSING OBJECTS
# ---------------------------------------------------------

joblib.dump(
    preprocessor,
    MODEL_DIR / "feature_preprocessor.joblib"
)

joblib.dump(
    label_encoder,
    MODEL_DIR / "label_encoder.joblib"
)

metadata = {
    "target_column": TARGET,
    "excluded_metadata": METADATA,
    "numeric_features": numeric_columns,
    "categorical_features": categorical_columns,
    "sentinel_columns": SENTINEL_COLUMNS,
    "class_names": label_encoder.classes_.tolist(),
    "number_of_classes": len(label_encoder.classes_),
    "transformed_feature_count": int(X_train_processed.shape[1])
}

with open(
    MODEL_DIR / "preprocessing_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4, ensure_ascii=False)


# ---------------------------------------------------------
# 15. FINAL SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 70)

print("Training feature shape:", X_train_processed.shape)
print("Validation feature shape:", X_validation_processed.shape)
print("Test feature shape:", X_test_processed.shape)

print("\nSaved preprocessing objects:")
print("models/feature_preprocessor.joblib")
print("models/label_encoder.joblib")
print("models/preprocessing_metadata.json")

print("\nSaved transformed datasets:")
print("data/processed/X_train.npy")
print("data/processed/X_validation.npy")
print("data/processed/X_test.npy")
print("data/processed/y_train.npy")
print("data/processed/y_validation.npy")
print("data/processed/y_test.npy")

print("\nALL PREPROCESSING CHECKS PASSED")