
import torch
import torch.nn as nn
import mlflow

from data import get_dataloaders
from models import MLP


# =========================
# 1. Device
# =========================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# =========================
# 2. Load Test Data
# =========================

_, _, test_loader = get_dataloaders(
    batch_size=64
)


# =========================
# 3. Create Model
# =========================

model = MLP().to(DEVICE)


# =========================
# 4. Load Best Model
# =========================

model.load_state_dict(
    torch.load(
        "models/best_mlp_cifar10.pth",
        map_location=DEVICE
    )
)

print("Best model loaded successfully.")


# =========================
# 5. Loss Function
# =========================

criterion = nn.CrossEntropyLoss()


# =========================
# 6. MLflow Setup
# =========================

mlflow.set_tracking_uri(
    "sqlite:///mlflow.db"
)

mlflow.set_experiment(
    "CIFAR10_MLP"
)


# =========================
# 7. Test Evaluation
# =========================

with mlflow.start_run(
    run_name="MLP_Final_Test_Evaluation"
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
    # 8. Calculate Metrics
    # =========================

    test_loss = (
        test_loss / len(test_loader)
    )

    test_accuracy = (
        100 * correct / total
    )


    # =========================
    # 9. Log Test Metrics
    # =========================

    mlflow.log_metrics({

        "test_loss": test_loss,

        "test_accuracy": test_accuracy

    })


    # =========================
    # 10. Log Best Model
    # =========================

    mlflow.log_artifact(
        "models/best_mlp_cifar10.pth"
    )


    # =========================
    # 11. Print Results
    # =========================

    print(
        f"Test Loss: {test_loss:.4f}"
    )

    print(
        f"Test Accuracy: {test_accuracy:.2f}%"
    )

    print(
        "Test results logged to MLflow."
    )
