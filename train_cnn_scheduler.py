import os
import torch
import torch.nn as nn
import torch.optim as optim
import mlflow

from data import get_dataloaders
from models import CNN


# =========================
# Settings
# =========================

BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 10


# =========================
# Device
# =========================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# =========================
# Data
# =========================

train_loader, val_loader, test_loader = get_dataloaders(
    batch_size=BATCH_SIZE
)


# =========================
# Model
# =========================

model = CNN().to(DEVICE)


# =========================
# Loss
# =========================

criterion = nn.CrossEntropyLoss()


# =========================
# Optimizer
# =========================

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# =========================
# Learning Rate Scheduler
# =========================

scheduler = optim.lr_scheduler.StepLR(
    optimizer,
    step_size=3,
    gamma=0.5
)


# =========================
# MLflow
# =========================

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("CIFAR10_CNN")


# =========================
# Training
# =========================

with mlflow.start_run(
    run_name="CNN_Learning_Rate_Scheduler"
):

    mlflow.log_params({
        "model": "CNN",
        "batch_size": BATCH_SIZE,
        "initial_learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "optimizer": "Adam",
        "scheduler": "StepLR",
        "step_size": 3,
        "gamma": 0.5
    })

    best_val_accuracy = 0.0

    for epoch in range(EPOCHS):

        # =========================
        # Training
        # =========================

        model.train()

        train_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

        train_loss = train_loss / len(train_loader)

        train_accuracy = 100 * correct / total


        # =========================
        # Validation
        # =========================

        model.eval()

        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)

                loss = criterion(outputs, labels)

                val_loss += loss.item()

                _, predicted = torch.max(outputs, 1)

                total += labels.size(0)

                correct += (predicted == labels).sum().item()

        val_loss = val_loss / len(val_loader)

        val_accuracy = 100 * correct / total


        # =========================
        # Current Learning Rate
        # =========================

        current_lr = optimizer.param_groups[0]["lr"]


        # =========================
        # MLflow Logging
        # =========================

        mlflow.log_metrics({
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "learning_rate": current_lr
        }, step=epoch)


        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_accuracy:.2f}% "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_accuracy:.2f}% "
            f"LR: {current_lr:.6f}"
        )


        # =========================
        # Save Best Model
        # =========================

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            os.makedirs("models", exist_ok=True)

            torch.save(
                model.state_dict(),
                "models/best_cnn_scheduler_cifar10.pth"
            )

            print(
                "Best Scheduler CNN saved with Val Acc:",
                f"{best_val_accuracy:.2f}%"
            )


        # =========================
        # Update Learning Rate
        # =========================

        scheduler.step()


    # =========================
    # Save Final Model
    # =========================

    torch.save(
        model.state_dict(),
        "models/cnn_scheduler_cifar10.pth"
    )

    mlflow.log_artifact(
        "models/cnn_scheduler_cifar10.pth"
    )

    mlflow.log_artifact(
        "models/best_cnn_scheduler_cifar10.pth"
    )

    mlflow.log_metric(
        "best_val_accuracy",
        best_val_accuracy
    )


    print(
        f"\nBest validation accuracy: "
        f"{best_val_accuracy:.2f}%"
    )

    print("Scheduler CNN model saved successfully.")