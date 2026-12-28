import json
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_PATH = Path(
    r"C:\Users\Elishba Kanwal\Desktop\Network_Intrusion_Detection\data\processed\quality_cleaned_dataset.parquet"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"

MAX_PER_CLASS = 10_000
RANDOM_STATE = 42

TARGET_COLUMN = "Label"


def main():

    print("=" * 70)
    print("NETWORK INTRUSION DETECTION")
    print("STRATIFIED DATA PREPARATION")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. LOAD ORIGINAL DATASET
    # --------------------------------------------------------

    print("\n1. Loading original dataset...")

    if not SOURCE_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {SOURCE_PATH}"
        )

    df = pd.read_parquet(SOURCE_PATH)

    print(f"Original records: {len(df):,}")
    print(f"Original columns: {len(df.columns)}")

    if TARGET_COLUMN not in df.columns:
        raise ValueError("Target column Label is missing.")

    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Target column contains missing labels.")

    # --------------------------------------------------------
    # 2. STRATIFIED CLASS SAMPLING
    # --------------------------------------------------------

    print("\n2. Sampling records from each class...")

    original_counts = df[TARGET_COLUMN].value_counts()

    sampled_parts = []

    for label, group in df.groupby(
        TARGET_COLUMN,
        observed=True,
        sort=True
    ):

        sample_size = min(len(group), MAX_PER_CLASS)

        class_sample = group.sample(
            n=sample_size,
            replace=False,
            random_state=RANDOM_STATE
        )

        sampled_parts.append(class_sample)

        print(
            f"{str(label):35} "
            f"Original: {len(group):>9,} "
            f"Selected: {sample_size:>7,}"
        )

    sampled = pd.concat(
        sampled_parts,
        ignore_index=True
    )

    # --------------------------------------------------------
    # 3. REMOVE DUPLICATES FROM THE SELECTED SAMPLE
    # --------------------------------------------------------

    print("\n3. Removing duplicate selected records...")

    before = len(sampled)

    sampled = sampled.drop_duplicates(
        ignore_index=True
    )

    removed = before - len(sampled)

    print(f"Selected records before: {before:,}")
    print(f"Duplicates removed: {removed:,}")
    print(f"Records after cleaning: {len(sampled):,}")

    # --------------------------------------------------------
    # 4. FIRST SPLIT: TRAIN + VALIDATION / TEST
    # --------------------------------------------------------

    print("\n4. Creating training and test datasets...")

    train_val, test = train_test_split(
        sampled,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=sampled[TARGET_COLUMN]
    )

    # --------------------------------------------------------
    # 5. SECOND SPLIT: TRAIN / VALIDATION
    # --------------------------------------------------------

    print("\n5. Separating training and validation datasets...")

    train, validation = train_test_split(
        train_val,
        test_size=0.15 / 0.85,
        random_state=RANDOM_STATE,
        stratify=train_val[TARGET_COLUMN]
    )

    # --------------------------------------------------------
    # 6. SAVE DATASETS
    # --------------------------------------------------------

    print("\n6. Saving Parquet datasets...")

    train_path = OUTPUT_DIR / "train.parquet"
    validation_path = OUTPUT_DIR / "validation.parquet"
    test_path = OUTPUT_DIR / "test.parquet"

    train.to_parquet(train_path, index=False)
    validation.to_parquet(validation_path, index=False)
    test.to_parquet(test_path, index=False)

    print("Training dataset:", train_path)
    print("Validation dataset:", validation_path)
    print("Test dataset:", test_path)

    # --------------------------------------------------------
    # 7. CREATE CLASS DISTRIBUTION REPORT
    # --------------------------------------------------------

    print("\n7. Creating class distribution report...")

    distribution = pd.DataFrame({
        "Original": original_counts,
        "Selected": sampled[TARGET_COLUMN].value_counts(),
        "Train": train[TARGET_COLUMN].value_counts(),
        "Validation": validation[TARGET_COLUMN].value_counts(),
        "Test": test[TARGET_COLUMN].value_counts()
    }).fillna(0).astype(int)

    distribution.index.name = TARGET_COLUMN

    report_path = REPORT_DIR / "class_distribution_by_split.csv"

    distribution.to_csv(report_path)

    print(distribution.to_string())

    # --------------------------------------------------------
    # 8. SAVE SAMPLING METADATA
    # --------------------------------------------------------

    metadata = {
        "source_dataset": str(SOURCE_PATH),
        "sampling_method": "Stratified random sampling",
        "maximum_records_per_class": MAX_PER_CLASS,
        "random_state": RANDOM_STATE,
        "duplicate_records_removed_from_sample": removed,
        "total_sampled_records": len(sampled),
        "training_records": len(train),
        "validation_records": len(validation),
        "test_records": len(test),
        "number_of_classes": int(sampled[TARGET_COLUMN].nunique()),
        "target_column": TARGET_COLUMN
    }

    metadata_path = OUTPUT_DIR / "sampling_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    # --------------------------------------------------------
    # 9. FINAL VERIFICATION
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("DATA PREPARATION COMPLETED")
    print("=" * 70)

    print(f"Training records:   {len(train):,}")
    print(f"Validation records: {len(validation):,}")
    print(f"Test records:       {len(test):,}")

    print(
        "\nTotal records verified:",
        len(train) + len(validation) + len(test)
    )

    print("\nNumber of classes:", sampled[TARGET_COLUMN].nunique())

    print("\nAll files saved successfully.")

    print("\nOriginal Project 1 dataset was not modified.")


if __name__ == "__main__":
    main()
