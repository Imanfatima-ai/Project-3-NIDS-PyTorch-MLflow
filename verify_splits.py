import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"

FILES = {
    "Train": DATA_DIR / "train.parquet",
    "Validation": DATA_DIR / "validation.parquet",
    "Test": DATA_DIR / "test.parquet"
}

TARGET = "Label"

print("=" * 70)
print("PROJECT 3 - SAVED DATASET VERIFICATION")
print("=" * 70)

datasets = {}

for name, path in FILES.items():

    print(f"\n{'=' * 55}")
    print(f"{name.upper()} DATASET")
    print("=" * 55)

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_parquet(path)
    datasets[name] = df

    print("Records:", f"{len(df):,}")
    print("Columns:", len(df.columns))
    print("Missing values:", f"{df.isna().sum().sum():,}")
    print("Duplicate rows:", f"{df.duplicated().sum():,}")

    print("\nTarget distribution:")
    print(df[TARGET].value_counts().sort_index().to_string())

    print("\nNumeric feature count:",
          len(df.select_dtypes(include="number").columns))

    print("Categorical feature count:",
          len(df.select_dtypes(include=["object", "category", "str"]).columns))

# ------------------------------------------------------------
# CHECK COLUMN CONSISTENCY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CROSS-SPLIT CONSISTENCY")
print("=" * 70)

reference_columns = list(datasets["Train"].columns)

for name, df in datasets.items():
    if list(df.columns) != reference_columns:
        raise ValueError(f"Column mismatch in {name}")

print("All splits have identical columns and column order.")

# ------------------------------------------------------------
# CHECK CLASS CONSISTENCY
# ------------------------------------------------------------

class_sets = {
    name: set(df[TARGET].astype(str).unique())
    for name, df in datasets.items()
}

for name, classes in class_sets.items():
    print(f"{name} classes:", len(classes))

if not (
    class_sets["Train"]
    == class_sets["Validation"]
    == class_sets["Test"]
):
    raise ValueError("Class mismatch between splits.")

print("All splits contain the same target classes.")

# ------------------------------------------------------------
# CHECK FEATURE VALUES
# ------------------------------------------------------------

for name, df in datasets.items():

    numeric = df.select_dtypes(include="number")

    values = numeric.to_numpy(
        dtype=np.float64,
        na_value=np.nan
    )

    infinite_count = np.isinf(values).sum()

    print(f"\n{name} infinite values:", infinite_count)

print("\n" + "=" * 70)
print("ALL DATASET VERIFICATION CHECKS COMPLETED")
print("=" * 70)
