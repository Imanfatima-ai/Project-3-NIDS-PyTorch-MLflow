
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"

BATCH_SIZE = 256


# ---------------------------------------------------------
# LOAD PROCESSED ARRAYS
# ---------------------------------------------------------

def load_processed_arrays():

    X_train = np.load(DATA_DIR / "X_train.npy")
    X_validation = np.load(DATA_DIR / "X_validation.npy")
    X_test = np.load(DATA_DIR / "X_test.npy")

    y_train = np.load(DATA_DIR / "y_train.npy")
    y_validation = np.load(DATA_DIR / "y_validation.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")

    return (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    )


# ---------------------------------------------------------
# CREATE PYTORCH DATASETS AND DATALOADERS
# ---------------------------------------------------------

def create_data_loaders(batch_size=BATCH_SIZE):

    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    ) = load_processed_arrays()

    # Convert NumPy arrays into PyTorch tensors.
    X_train_tensor = torch.from_numpy(
        X_train.astype(np.float32, copy=False)
    )

    X_validation_tensor = torch.from_numpy(
        X_validation.astype(np.float32, copy=False)
    )

    X_test_tensor = torch.from_numpy(
        X_test.astype(np.float32, copy=False)
    )

    y_train_tensor = torch.from_numpy(
        y_train.astype(np.int64, copy=False)
    )

    y_validation_tensor = torch.from_numpy(
        y_validation.astype(np.int64, copy=False)
    )

    y_test_tensor = torch.from_numpy(
        y_test.astype(np.int64, copy=False)
    )

    # Create TensorDatasets.
    train_dataset = TensorDataset(
        X_train_tensor,
        y_train_tensor
    )

    validation_dataset = TensorDataset(
        X_validation_tensor,
        y_validation_tensor
    )

    test_dataset = TensorDataset(
        X_test_tensor,
        y_test_tensor
    )

    # Create DataLoaders.
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False
    )

    # Calculate class weights from training labels only.
    # Square-root weighting moderates the very large weights
    # that ordinary inverse-frequency weighting can produce.
    number_of_classes = len(np.unique(y_train))

    class_counts = np.bincount(
        y_train,
        minlength=number_of_classes
    )

    if np.any(class_counts == 0):
        raise ValueError(
            "At least one class is missing from training data."
        )

    total_records = len(y_train)

    class_weights = np.sqrt(
        total_records / (number_of_classes * class_counts)
    )

    # Normalize weights so their average is approximately 1.
    class_weights = class_weights / class_weights.mean()

    class_weights_tensor = torch.tensor(
        class_weights,
        dtype=torch.float32
    )

    return (
        train_loader,
        validation_loader,
        test_loader,
        class_weights_tensor
    )


# ---------------------------------------------------------
# VERIFY DATALOADERS
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 70)
    print("PROJECT 3 - PYTORCH DATALOADER VERIFICATION")
    print("=" * 70)

    (
        train_loader,
        validation_loader,
        test_loader,
        class_weights
    ) = create_data_loaders()

    print("\nDATASET SIZES")
    print("-" * 50)

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(validation_loader))
    print("Test batches:", len(test_loader))

    print("\nBATCH VERIFICATION")
    print("-" * 50)

    features, labels = next(iter(train_loader))

    print("Feature batch shape:", tuple(features.shape))
    print("Target batch shape:", tuple(labels.shape))
    print("Feature tensor dtype:", features.dtype)
    print("Target tensor dtype:", labels.dtype)

    print("\nCLASS WEIGHTS")
    print("-" * 50)

    for class_id, weight in enumerate(class_weights):
        print(f"Class {class_id:2d}: {weight.item():.4f}")

    print("\nDEVICE")
    print("-" * 50)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Selected device:", device)

    print("\nALL DATALOADER CHECKS COMPLETED")
