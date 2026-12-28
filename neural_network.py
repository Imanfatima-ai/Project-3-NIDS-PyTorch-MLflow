
import torch
import torch.nn as nn


class NetworkIntrusionMLP(nn.Module):
    """
    Multilayer Perceptron for 15-class network intrusion detection.
    """

    def __init__(
        self,
        input_features=88,
        num_classes=15,
        dropout_rate=0.30
    ):
        super().__init__()

        self.network = nn.Sequential(

            # Hidden layer 1: 88 -> 256
            nn.Linear(input_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            # Hidden layer 2: 256 -> 128
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            # Hidden layer 3: 128 -> 64
            nn.Linear(128, 64),
            nn.ReLU(),

            # Output layer: 64 -> 15
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":

    print("=" * 70)
    print("PROJECT 3 - PYTORCH MODEL VERIFICATION")
    print("=" * 70)

    # Use CPU for this project.
    device = torch.device("cpu")

    # Create the model.
    model = NetworkIntrusionMLP(
        input_features=88,
        num_classes=15,
        dropout_rate=0.30
    ).to(device)

    print("\nMODEL ARCHITECTURE")
    print("-" * 50)
    print(model)

    # Count trainable parameters.
    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\nMODEL PARAMETERS")
    print("-" * 50)
    print("Trainable parameters:", f"{total_parameters:,}")

    # Test using a batch from the real DataLoader.
    from src.training.data_loader import create_data_loaders

    train_loader, _, _, _ = create_data_loaders()

    features, labels = next(iter(train_loader))

    model.eval()

    with torch.no_grad():
        outputs = model(features.to(device))

    print("\nFORWARD PASS VERIFICATION")
    print("-" * 50)
    print("Input shape:", tuple(features.shape))
    print("Output shape:", tuple(outputs.shape))
    print("Target shape:", tuple(labels.shape))
    print("Output data type:", outputs.dtype)

    if outputs.shape != (256, 15):
        raise ValueError("Unexpected model output shape.")

    if not torch.isfinite(outputs).all():
        raise ValueError("Model produced NaN or infinite outputs.")

    print("\nModel device:", device)
    print("\nALL MODEL CHECKS PASSED")
