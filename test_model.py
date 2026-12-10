
import torch

from models import CNN


# =========================
# 1. Create CNN Model
# =========================

model = CNN()


# =========================
# 2. Create Dummy Images
# =========================

x = torch.randn(
    64,
    3,
    32,
    32
)


# =========================
# 3. Forward Pass
# =========================

output = model(x)


# =========================
# 4. Print Shapes
# =========================

print("Input shape:", x.shape)

print("Output shape:", output.shape)

