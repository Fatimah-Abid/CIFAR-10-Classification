from data import get_dataloaders


train_loader, val_loader, test_loader = get_dataloaders(
    batch_size=64
)


train_images, train_labels = next(iter(train_loader))
val_images, val_labels = next(iter(val_loader))
test_images, test_labels = next(iter(test_loader))


print("Train images:", train_images.shape)
print("Train labels:", train_labels.shape)

print("Validation images:", val_images.shape)
print("Validation labels:", val_labels.shape)

print("Test images:", test_images.shape)
print("Test labels:", test_labels.shape)