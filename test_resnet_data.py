from data_resnet import get_resnet_dataloaders


train_loader, val_loader, test_loader = get_resnet_dataloaders(
    batch_size=8
)


images, labels = next(iter(train_loader))


print("Images shape:", images.shape)
print("Labels shape:", labels.shape)