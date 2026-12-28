
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.models.neural_network import NetworkIntrusionMLP
from src.training.data_loader import create_data_loaders


# ---------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

RANDOM_SEED = 42
EPOCHS = 30
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
PATIENCE = 5

INPUT_FEATURES = 88
NUM_CLASSES = 15
DROPOUT_RATE = 0.30


# ---------------------------------------------------------
# 2. REPRODUCIBILITY
# ---------------------------------------------------------

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ---------------------------------------------------------
# 3. LOAD DATA
# ---------------------------------------------------------

print("=" * 70)
print("PROJECT 3 - NEURAL NETWORK TRAINING")
print("=" * 70)

(
    train_loader,
    validation_loader,
    test_loader,
    class_weights
) = create_data_loaders()

print("\nDATA LOADERS READY")
print("-" * 50)

print("Training batches:", len(train_loader))
print("Validation batches:", len(validation_loader))
print("Test batches:", len(test_loader))

# Keep the test loader unused until final evaluation.


# ---------------------------------------------------------
# 4. INITIALIZE MODEL
# ---------------------------------------------------------

model = NetworkIntrusionMLP(
    input_features=INPUT_FEATURES,
    num_classes=NUM_CLASSES,
    dropout_rate=DROPOUT_RATE
).to(DEVICE)

print("\nMODEL INITIALIZED")
print("-" * 50)

print("Architecture:", model.__class__.__name__)
print("Input features:", INPUT_FEATURES)
print("Output classes:", NUM_CLASSES)
print("Device:", DEVICE)


# ---------------------------------------------------------
# 5. LOSS FUNCTION AND OPTIMIZER
# ---------------------------------------------------------

criterion = nn.CrossEntropyLoss(
    weight=class_weights.to(DEVICE)
)

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)


# ---------------------------------------------------------
# 6. TRAINING FUNCTION
# ---------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0.0
    total_records = 0

    for features, labels in loader:

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        # Clear gradients from the previous batch.
        optimizer.zero_grad()

        # Forward pass.
        outputs = model(features)

        # Calculate weighted classification loss.
        loss = criterion(outputs, labels)

        # Backpropagation.
        loss.backward()

        # Limit unusually large gradients.
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        # Update model parameters.
        optimizer.step()

        batch_size = features.size(0)

        total_loss += loss.item() * batch_size
        total_records += batch_size

    average_loss = total_loss / total_records

    return average_loss


# ---------------------------------------------------------
# 7. VALIDATION FUNCTION
# ---------------------------------------------------------

def validate_one_epoch(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    total_records = 0

    all_predictions = []
    all_targets = []

    with torch.no_grad():

        for features, labels in loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(features)

            loss = criterion(outputs, labels)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            batch_size = features.size(0)

            total_loss += loss.item() * batch_size
            total_records += batch_size

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_targets.extend(
                labels.cpu().numpy()
            )

    average_loss = total_loss / total_records

    accuracy = accuracy_score(
        all_targets,
        all_predictions
    )

    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return average_loss, accuracy, macro_f1


# ---------------------------------------------------------
# 8. TRAINING LOOP WITH EARLY STOPPING
# ---------------------------------------------------------

history = []

best_validation_loss = float("inf")
epochs_without_improvement = 0

checkpoint_path = MODEL_DIR / "best_pytorch_model.pt"

print("\nSTARTING TRAINING")
print("=" * 70)

for epoch in range(1, EPOCHS + 1):

    train_loss = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer
    )

    (
        validation_loss,
        validation_accuracy,
        validation_macro_f1
    ) = validate_one_epoch(
        model,
        validation_loader,
        criterion
    )

    # Update learning rate based on validation loss.
    scheduler.step(validation_loss)

    current_lr = optimizer.param_groups[0]["lr"]

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "validation_macro_f1": validation_macro_f1,
        "learning_rate": current_lr
    })

    print(
        f"Epoch [{epoch:02d}/{EPOCHS}] | "
        f"Train Loss: {train_loss:.5f} | "
        f"Val Loss: {validation_loss:.5f} | "
        f"Val Accuracy: {validation_accuracy:.4f} | "
        f"Val Macro F1: {validation_macro_f1:.4f} | "
        f"LR: {current_lr:.6f}"
    )

    # Save the checkpoint with the lowest validation loss.
    if validation_loss < best_validation_loss:

        best_validation_loss = validation_loss
        epochs_without_improvement = 0

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_validation_loss": best_validation_loss,
                "validation_accuracy": validation_accuracy,
                "validation_macro_f1": validation_macro_f1,
                "input_features": INPUT_FEATURES,
                "num_classes": NUM_CLASSES,
                "dropout_rate": DROPOUT_RATE
            },
            checkpoint_path
        )

        print("  -> Best model checkpoint saved.")

    else:

        epochs_without_improvement += 1

    # Stop if validation loss does not improve.
    if epochs_without_improvement >= PATIENCE:

        print(
            f"\nEarly stopping triggered after epoch {epoch}."
        )

        break


# ---------------------------------------------------------
# 9. SAVE TRAINING HISTORY
# ---------------------------------------------------------

history_df = pd.DataFrame(history)

history_path = REPORT_DIR / "training_history.csv"

history_df.to_csv(
    history_path,
    index=False
)


# ---------------------------------------------------------
# 10. FINAL TRAINING SUMMARY
# ---------------------------------------------------------

best_epoch = int(history_df.loc[
    history_df["validation_loss"].idxmin(),
    "epoch"
])

best_row = history_df.loc[
    history_df["validation_loss"].idxmin()
]

print("\n" + "=" * 70)
print("TRAINING COMPLETED")
print("=" * 70)

print("Epochs completed:", len(history_df))
print("Best epoch:", best_epoch)
print("Best validation loss:", f"{best_row['validation_loss']:.5f}")
print("Validation accuracy at best epoch:",
      f"{best_row['validation_accuracy']:.4f}")
print("Validation macro F1 at best epoch:",
      f"{best_row['validation_macro_f1']:.4f}")

print("\nSAVED FILES")
print("-" * 50)

print("Model:", checkpoint_path)
print("History:", history_path)

print("\nTEST DATA HAS NOT BEEN USED.")
print("\nNEURAL NETWORK TRAINING FINISHED.")
