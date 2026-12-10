import torch
import torch.nn as nn
import torch.optim as optim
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
# Hyperparameters
# =========================

BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 15


# =========================
# Data
# =========================

train_loader, val_loader, _ = get_dataloaders(
    batch_size=BATCH_SIZE
)


# =========================
# Model
# =========================

model = CNN().to(DEVICE)


# =========================
# Loss & Optimizer
# =========================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# =========================
# Scheduler
# =========================

scheduler = optim.lr_scheduler.StepLR(
    optimizer,
    step_size=5,
    gamma=0.5
)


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
# Training
# =========================

with mlflow.start_run(
    run_name="CNN_Proper_Augmentation_Scheduler"
):

    mlflow.log_params({
        "model": "CNN",
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "optimizer": "Adam",
        "augmentation": True,
        "scheduler": "StepLR",
        "step_size": 5,
        "gamma": 0.5
    })


    best_val_accuracy = 0.0


    for epoch in range(EPOCHS):

        # =========================
        # Training
        # =========================

        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0


        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()


            train_loss += loss.item()

            _, predicted = torch.max(
                outputs,
                1
            )

            train_total += labels.size(0)

            train_correct += (
                predicted == labels
            ).sum().item()


        train_loss /= len(train_loader)

        train_accuracy = (
            100 * train_correct / train_total
        )


        # =========================
        # Validation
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


        val_loss /= len(val_loader)

        val_accuracy = (
            100 * val_correct / val_total
        )


        # =========================
        # Scheduler
        # =========================

        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]


        # =========================
        # MLflow
        # =========================

        mlflow.log_metrics({
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "learning_rate": current_lr
        }, step=epoch + 1)


        # =========================
        # Save Best Model
        # =========================

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                model.state_dict(),
                "models/best_cnn_aug_scheduler_cifar10.pth"
            )


        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_accuracy:.2f}% "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_accuracy:.2f}% "
            f"LR: {current_lr:.6f}"
        )


    # =========================
    # Final Artifact
    # =========================

    torch.save(
        model.state_dict(),
        "models/cnn_aug_scheduler_cifar10.pth"
    )

    mlflow.log_artifact(
        "models/best_cnn_aug_scheduler_cifar10.pth"
    )

    mlflow.log_artifact(
        "models/cnn_aug_scheduler_cifar10.pth"
    )


    print(
        f"Best validation accuracy: "
        f"{best_val_accuracy:.2f}%"
    )

    print(
        "CNN augmentation + scheduler "
        "training complete."
    )