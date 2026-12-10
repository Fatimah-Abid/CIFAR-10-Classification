import torch
import torch.nn as nn
import mlflow

from torch.utils.data import DataLoader, Subset

from data_resnet import get_resnet_dataloaders
from models import ResNet50Transfer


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

_, _, test_loader = get_resnet_dataloaders(
    batch_size=32
)

# Use only 2,000 test images
test_subset = Subset(
    test_loader.dataset,
    range(2000)
)

test_loader = DataLoader(
    test_subset,
    batch_size=32,
    shuffle=False
)

print("Testing on 2,000 test images.")


# =========================
# Model
# =========================

model = ResNet50Transfer().to(DEVICE)


# =========================
# Load Best Model
# =========================

model.load_state_dict(
    torch.load(
        "models/best_resnet50_cifar10.pth",
        map_location=DEVICE
    )
)

print("Best ResNet50 loaded successfully.")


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
    "CIFAR10_ResNet50"
)


# =========================
# Evaluation
# =========================

with mlflow.start_run(
    run_name="ResNet50_Final_Test_2000"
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

    test_loss = (
        test_loss / len(test_loader)
    )

    test_accuracy = (
        100 * correct / total
    )


    # =========================
    # MLflow Logging
    # =========================

    mlflow.log_metrics({
        "test_loss": test_loss,
        "test_accuracy": test_accuracy
    })

    mlflow.log_param(
        "test_subset_size",
        2000
    )

    mlflow.log_artifact(
        "models/best_resnet50_cifar10.pth"
    )


    # =========================
    # Results
    # =========================

    print(
        f"Test Loss: {test_loss:.4f}"
    )

    print(
        f"Test Accuracy: {test_accuracy:.2f}%"
    )

    print(
        "ResNet50 test results "
        "logged to MLflow."
    )