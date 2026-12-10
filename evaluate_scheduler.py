import torch
import torch.nn as nn
import mlflow

from data import get_dataloaders
from models import CNN


# =========================
# Device
# =========================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# =========================
# Test Data
# =========================

_, _, test_loader = get_dataloaders(
    batch_size=64
)


# =========================
# Model
# =========================

model = CNN().to(DEVICE)


# =========================
# Load Best Model
# =========================

model.load_state_dict(
    torch.load(
        "models/best_cnn_scheduler_cifar10.pth",
        map_location=DEVICE
    )
)

print("Best Scheduler CNN loaded successfully.")


# =========================
# Loss
# =========================

criterion = nn.CrossEntropyLoss()


# =========================
# MLflow
# =========================

mlflow.set_tracking_uri(
    "sqlite:///mlflow.db"
)

mlflow.set_experiment(
    "CIFAR10_CNN"
)


# =========================
# Evaluation
# =========================

with mlflow.start_run(
    run_name="CNN_Scheduler_Final_Test"
):

    model.eval()

    test_loss = 0.0

    correct = 0

    total = 0


    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)


            outputs = model(images)


            loss = criterion(
                outputs,
                labels
            )


            test_loss += loss.item()


            _, predicted = torch.max(
                outputs,
                1
            )


            total += labels.size(0)


            correct += (
                predicted == labels
            ).sum().item()


    # =========================
    # Final Metrics
    # =========================

    test_loss = test_loss / len(test_loader)

    test_accuracy = (
        100 * correct / total
    )


    # =========================
    # Log to MLflow
    # =========================

    mlflow.log_metrics({
        "test_loss": test_loss,
        "test_accuracy": test_accuracy
    })


    mlflow.log_artifact(
        "models/best_cnn_scheduler_cifar10.pth"
    )


    # =========================
    # Print Results
    # =========================

    print(
        f"Test Loss: {test_loss:.4f}"
    )

    print(
        f"Test Accuracy: {test_accuracy:.2f}%"
    )

    print(
        "Scheduler CNN test results "
        "logged to MLflow."
    )