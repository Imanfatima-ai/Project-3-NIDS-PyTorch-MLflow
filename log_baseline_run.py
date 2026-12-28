
import json
import mlflow
import pandas as pd

from pathlib import Path


# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MLFLOW_DIR = ROOT / "mlruns"
MLFLOW_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = ROOT / "mlflow.db"

mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")
mlflow.set_experiment("Network_Intrusion_PyTorch")
# ---------------------------------------------------------
# 2. LOAD EXISTING RESULTS
# ---------------------------------------------------------

history_path = REPORT_DIR / "training_history.csv"
metrics_path = REPORT_DIR / "test_metrics.json"

history = pd.read_csv(history_path)

with open(metrics_path, "r", encoding="utf-8") as file:
    test_metrics = json.load(file)

best_row = history.loc[
    history["validation_loss"].idxmin()
]


# ---------------------------------------------------------
# 3. DEFINE EXPERIMENT PARAMETERS
# ---------------------------------------------------------

parameters = {
    "model": "NetworkIntrusionMLP",
    "input_features": 88,
    "hidden_layers": "256-128-64",
    "output_classes": 15,
    "dropout_rate": 0.30,
    "optimizer": "AdamW",
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "loss_function": "Weighted CrossEntropyLoss",
    "batch_size": 256,
    "maximum_epochs": 30,
    "early_stopping_patience": 5,
    "random_seed": 42,
    "device": "cpu",
    "training_records": 45649,
    "validation_records": 9782,
    "test_records": 9782,
    "training_epochs_completed": len(history),
    "best_epoch": int(best_row["epoch"]),
    "checkpoint_selection": "lowest_validation_loss"
}


# ---------------------------------------------------------
# 4. DEFINE TRAINING AND VALIDATION METRICS
# ---------------------------------------------------------

training_metrics = {
    "best_train_loss": float(best_row["train_loss"]),
    "best_validation_loss": float(best_row["validation_loss"]),
    "best_validation_accuracy": float(
        best_row["validation_accuracy"]
    ),
    "best_validation_macro_f1": float(
        best_row["validation_macro_f1"]
    )
}


# ---------------------------------------------------------
# 5. LOG EXISTING BASELINE EXPERIMENT
# ---------------------------------------------------------

print("=" * 70)
print("PROJECT 3 - MLFLOW BASELINE TRACKING")
print("=" * 70)

with mlflow.start_run(
    run_name="baseline_mlp_completed_training"
) as run:

    # Log model configuration and training parameters.
    mlflow.log_params(parameters)

    # Log best validation results.
    mlflow.log_metrics(training_metrics)

    # Log final test metrics.
    for metric_name in [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1"
    ]:

        mlflow.log_metric(
            f"test_{metric_name}",
            float(test_metrics[metric_name])
        )

    # Log the final checkpoint and preprocessing objects.
    for filename in [
        "best_pytorch_model.pt",
        "feature_preprocessor.joblib",
        "label_encoder.joblib",
        "preprocessing_metadata.json"
    ]:

        file_path = MODEL_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        mlflow.log_artifact(
            str(file_path),
            artifact_path="models"
        )

    # Log training history and evaluation reports.
    for filename in [
        "training_history.csv",
        "classification_report.csv",
        "confusion_matrix.csv",
        "test_predictions.csv",
        "test_metrics.json"
    ]:

        file_path = REPORT_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        mlflow.log_artifact(
            str(file_path),
            artifact_path="reports"
        )

    print("\nMLFLOW RUN CREATED")
    print("-" * 50)

    print("Experiment:", "Network_Intrusion_PyTorch")
    print("Run name:", "baseline_mlp_completed_training")
    print("Run ID:", run.info.run_id)
    print("Tracking URI:", mlflow.get_tracking_uri())

    print("\nLogged parameters:", len(parameters))
    print("Logged training metrics:", len(training_metrics))
    print("Logged test metrics:", 5)

    print("\nModel and report artifacts uploaded to MLflow.")

print("\n" + "=" * 70)
print("BASELINE MLFLOW TRACKING COMPLETED")
print("=" * 70)
