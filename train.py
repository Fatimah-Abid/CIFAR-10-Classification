
import os
import torch
import torch.nn as nn
import torch.optim as optim
import mlflow

from data import get_dataloaders
from models import MLP


# =========================
# 1. Hyperparameters
# =========================

BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 10


# =========================
# 2. Device
# =========================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# =========================
# 3. Load Data
# =========================

train_loader, val_loader, test_loader = get_dataloaders(
    batch_size=BATCH_SIZE
)


# =========================
# 4. Create Model
# =========================

model = MLP().to(DEVICE)


# =========================
# 5. Loss Function
# =========================

criterion = nn.CrossEntropyLoss()


# =========================
# 6. Optimizer
# =========================

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# =========================
# 7. MLflow Setup
# =========================

mlflow.set_tracking_uri("sqlite:///mlflow.db")

print(
    "MLflow tracking URI:",
    mlflow.get_tracking_uri()
)

mlflow.set_experiment("CIFAR10_MLP")


# =========================
# 8. Start MLflow Run
# =========================

with mlflow.start_run():

    # Track the best validation accuracy
    best_val_accuracy = 0.0

    mlflow.log_params({
        "model": "MLP",
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "optimizer": "Adam"
    })


    # =========================
    # 9. Training Loop
    # =========================

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0


        # -------- Training --------

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()


            # Statistics

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (
                predicted == labels
            ).sum().item()


        train_loss = (
            running_loss / len(train_loader)
        )

        train_accuracy = (
            100 * correct / total
        )


        # =========================
        # 10. Validation
        # =========================

        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0


        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels
                )

                val_loss += loss.item()

                _, predicted = torch.max(
                    outputs,
                    1
                )

                val_total += labels.size(0)

                val_correct += (
                    predicted == labels
                ).sum().item()


        val_loss = (
            val_loss / len(val_loader)
        )

        val_accuracy = (
            100 * val_correct / val_total
        )


        # =========================
        # 11. Print Results
        # =========================

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_accuracy:.2f}% "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_accuracy:.2f}%"
        )


        # =========================
        # 12. Log Metrics to MLflow
        # =========================

        mlflow.log_metrics({

            "train_loss": train_loss,

            "train_accuracy": train_accuracy,

            "val_loss": val_loss,

            "val_accuracy": val_accuracy

        }, step=epoch)


        # =========================
        # 13. Save Best Model
        # =========================

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            best_model_path = (
                "models/best_mlp_cifar10.pth"
            )

            # Make sure models folder exists
            os.makedirs(
                "models",
                exist_ok=True
            )

            torch.save(
                model.state_dict(),
                best_model_path
            )

            mlflow.log_metric(
                "best_val_accuracy",
                best_val_accuracy,
                step=epoch
            )

            print(
                "Best model saved with Val Acc:",
                f"{best_val_accuracy:.2f}%"
            )


    # =========================
    # 14. Save Final Model
    # =========================

    os.makedirs(
        "models",
        exist_ok=True
    )

    model_path = "models/mlp_cifar10.pth"

    torch.save(
        model.state_dict(),
        model_path
    )

    mlflow.log_artifact(
        model_path
    )

    # Also log the best model to MLflow
    mlflow.log_artifact(
        "models/best_mlp_cifar10.pth"
    )

    print(
        "Model saved:",
        model_path
    )

    print(
        "Best validation accuracy:",
        f"{best_val_accuracy:.2f}%"
    )

