import torch
from torchvision import models
from data_resnet import get_resnet_dataloaders


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# Load pretrained ResNet50
resnet = models.resnet50(
    weights=models.ResNet50_Weights.DEFAULT
)

# Remove final classification layer
feature_extractor = torch.nn.Sequential(
    *list(resnet.children())[:-1]
)

feature_extractor = feature_extractor.to(DEVICE)

# Freeze ResNet
feature_extractor.eval()

for param in feature_extractor.parameters():
    param.requires_grad = False


# Data
train_loader, val_loader, test_loader = get_resnet_dataloaders(
    batch_size=16
)


def extract_features(loader):

    features = []
    labels_list = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            outputs = feature_extractor(images)

            # Convert [batch, 2048, 1, 1]
            # into [batch, 2048]

            outputs = outputs.view(
                outputs.size(0),
                -1
            )

            features.append(
                outputs.cpu()
            )

            labels_list.append(
                labels
            )

    features = torch.cat(features)
    labels_list = torch.cat(labels_list)

    return features, labels_list


print("Extracting training features...")

train_features, train_labels = extract_features(
    train_loader
)

print(
    "Training features:",
    train_features.shape
)


print("Extracting validation features...")

val_features, val_labels = extract_features(
    val_loader
)

print(
    "Validation features:",
    val_features.shape
)


# Save features

torch.save(
    {
        "features": train_features,
        "labels": train_labels
    },
    "data/resnet_train_features.pt"
)

torch.save(
    {
        "features": val_features,
        "labels": val_labels
    },
    "data/resnet_val_features.pt"
)


print("Features saved successfully.")