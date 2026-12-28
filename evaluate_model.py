
import json
import joblib
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.models.neural_network import NetworkIntrusionMLP
from src.training.data_loader import create_data_loaders


# ---------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

DEVICE = torch.device("cpu")

CHECKPOINT_PATH = MODEL_DIR / "best_pytorch_model.pt"
ENCODER_PATH = MODEL_DIR / "label_encoder.joblib"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 2. LOAD TEST DATA
# ---------------------------------------------------------

print("=" * 70)
print("PROJECT 3 - FINAL TEST EVALUATION")
print("=" * 70)

_, _, test_loader, _ = create_data_loaders()

print("\nTest DataLoader loaded.")
print("Test batches:", len(test_loader))


# ---------------------------------------------------------
# 3. LOAD LABEL ENCODER
# ---------------------------------------------------------

label_encoder = joblib.load(ENCODER_PATH)

class_names = label_encoder.classes_.tolist()
num_classes = len(class_names)

print("\nNumber of classes:", num_classes)


# ---------------------------------------------------------
# 4. LOAD BEST MODEL CHECKPOINT
# ---------------------------------------------------------

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(CHECKPOINT_PATH)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = NetworkIntrusionMLP(
    input_features=checkpoint["input_features"],
    num_classes=checkpoint["num_classes"],
    dropout_rate=checkpoint["dropout_rate"]
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("\nBEST MODEL LOADED")
print("-" * 50)
print("Checkpoint epoch:", checkpoint["epoch"])
print("Best validation loss:",
      f"{checkpoint['best_validation_loss']:.5f}")


# ---------------------------------------------------------
# 5. GENERATE TEST PREDICTIONS
# ---------------------------------------------------------

all_predictions = []
all_targets = []

print("\nGENERATING TEST PREDICTIONS")
print("-" * 50)

with torch.no_grad():

    for features, labels in test_loader:

        features = features.to(DEVICE)

        outputs = model(features)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_targets.extend(
            labels.numpy()
        )

y_true = np.asarray(all_targets)
y_pred = np.asarray(all_predictions)

if len(y_true) != len(y_pred):
    raise ValueError("Prediction and target lengths do not match.")

if not np.isfinite(y_pred).all():
    raise ValueError("Invalid predictions detected.")


# ---------------------------------------------------------
# 6. CALCULATE OVERALL METRICS
# ---------------------------------------------------------

accuracy = accuracy_score(y_true, y_pred)

macro_precision = precision_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)


# ---------------------------------------------------------
# 7. GENERATE CLASSIFICATION REPORT
# ---------------------------------------------------------

report_dict = classification_report(
    y_true,
    y_pred,
    labels=list(range(num_classes)),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report_dict).transpose()

report_path = REPORT_DIR / "classification_report.csv"

report_df.to_csv(report_path)


# ---------------------------------------------------------
# 8. GENERATE CONFUSION MATRIX
# ---------------------------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(num_classes))
)

confusion_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)

confusion_path = REPORT_DIR / "confusion_matrix.csv"

confusion_df.to_csv(confusion_path)


# ---------------------------------------------------------
# 9. SAVE PREDICTIONS
# ---------------------------------------------------------

predictions_df = pd.DataFrame({
    "Actual_Class_ID": y_true,
    "Predicted_Class_ID": y_pred,
    "Actual_Label": label_encoder.inverse_transform(y_true),
    "Predicted_Label": label_encoder.inverse_transform(y_pred)
})

predictions_path = REPORT_DIR / "test_predictions.csv"

predictions_df.to_csv(
    predictions_path,
    index=False
)


# ---------------------------------------------------------
# 10. SAVE SUMMARY METRICS
# ---------------------------------------------------------

summary = {
    "checkpoint_epoch": int(checkpoint["epoch"]),
    "test_records": int(len(y_true)),
    "number_of_classes": int(num_classes),
    "accuracy": float(accuracy),
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1)
}

summary_path = REPORT_DIR / "test_metrics.json"

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)


# ---------------------------------------------------------
# 11. DISPLAY RESULTS
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("OVERALL TEST METRICS")
print("=" * 70)

print("Test records:", f"{len(y_true):,}")
print("Accuracy:", f"{accuracy:.4f}")
print("Macro Precision:", f"{macro_precision:.4f}")
print("Macro Recall:", f"{macro_recall:.4f}")
print("Macro F1:", f"{macro_f1:.4f}")
print("Weighted F1:", f"{weighted_f1:.4f}")


print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=0
    )
)


print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print(confusion_df.to_string())


# ---------------------------------------------------------
# 12. FINAL SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("TEST EVALUATION COMPLETED")
print("=" * 70)

print("\nSaved reports:")
print("1.", report_path)
print("2.", confusion_path)
print("3.", predictions_path)
print("4.", summary_path)

print("\nThe test set was used only for final evaluation.")
