import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms


def get_resnet_dataloaders(batch_size=16):

    transform = transforms.Compose([

        transforms.Resize((224, 224)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        )
    ])


    # Full CIFAR-10 training dataset
    full_train_dataset = datasets.CIFAR10(
        root="data",
        train=True,
        download=True,
        transform=transform
    )


    # Use only 10,000 images for CPU-friendly experiment
    train_subset = Subset(
        full_train_dataset,
        range(10000)
    )


    # Split:
    # 8,000 training
    # 2,000 validation

    train_dataset, val_dataset = random_split(
        train_subset,
        [8000, 2000]
    )


    # Test dataset
    test_dataset = datasets.CIFAR10(
        root="data",
        train=False,
        download=True,
        transform=transform
    )


    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )


    return train_loader, val_loader, test_loader