
import torch
from models import ResNet50Transfer


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


model = ResNet50Transfer().to(DEVICE)

# Only ONE image
x = torch.randn(1, 3, 224, 224).to(DEVICE)


with torch.no_grad():

    output = model(x)


print("Input shape:", x.shape)
print("Output shape:", output.shape)