import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def get_dataloaders(batch_size=64):

    # =========================
    # Training Transform
    # =========================

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5)
        )
    ])


    # =========================
    # Validation/Test Transform
    # =========================

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5)
        )
    ])


    # =========================
    # Separate Train Dataset
    # =========================

    train_full = datasets.CIFAR10(
        root="data",
        train=True,
        download=True,
        transform=train_transform
    )


    # =========================
    # Separate Validation Dataset
    # =========================

    val_full = datasets.CIFAR10(
        root="data",
        train=True,
        download=True,
        transform=test_transform
    )


    # =========================
    # Fixed Train / Validation Split
    # =========================

    generator = torch.Generator().manual_seed(42)

    indices = torch.randperm(
        len(train_full),
        generator=generator
    )

    train_indices = indices[:40000]
    val_indices = indices[40000:50000]


    train_dataset = Subset(
        train_full,
        train_indices
    )

    val_dataset = Subset(
        val_full,
        val_indices
    )


    # =========================
    # Test Dataset
    # =========================

    test_dataset = datasets.CIFAR10(
        root="data",
        train=False,
        download=True,
        transform=test_transform
    )


    # =========================
    # DataLoaders
    # =========================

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