
import io
import torch
import torch.nn.functional as F

from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from torchvision import transforms

from src.models import CNN


# =========================
# FastAPI App
# =========================

app = FastAPI(
    title="CIFAR-10 CNN Classifier",
    description="Image classification API using PyTorch CNN",
    version="1.0"
)


# =========================
# Device
# =========================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =========================
# CIFAR-10 Classes
# =========================

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]


# =========================
# Image Transform
# =========================

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])


# =========================
# Load Trained Model
# =========================

model = CNN().to(DEVICE)

model.load_state_dict(
    torch.load(
        "models/best_cnn_aug_scheduler_cifar10.pth",
        map_location=DEVICE
    )
)

model.eval()

print("Augmented CNN model loaded successfully.")


# =========================
# Home Page
# =========================

@app.get("/", response_class=HTMLResponse)
def home():

    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>CIFAR-10 CNN Classifier</title>

        <style>
            body {
                font-family: Arial, sans-serif;
                text-align: center;
                margin-top: 80px;
            }

            h1 {
                color: #333;
            }

            form {
                margin-top: 30px;
            }

            button {
                padding: 10px 20px;
                cursor: pointer;
            }
        </style>
    </head>

    <body>

        <h1>CIFAR-10 Image Classifier</h1>

        <p>Upload an image to classify it.</p>

        <form action="/predict" method="post"
              enctype="multipart/form-data">

            <input
                type="file"
                name="file"
                accept="image/*"
                required
            >

            <br><br>

            <button type="submit">
                Predict
            </button>

        </form>

    </body>
    </html>
    """


# =========================
# Prediction Endpoint
# =========================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # -------------------------
    # Validate file type
    # -------------------------

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/jpg",
        "image/webp"
    ]:
        return {
            "error": "Invalid file type. Please upload a JPG, PNG, or WEBP image."
        }

    try:

        # -------------------------
        # Read uploaded file
        # -------------------------

        contents = await file.read()

        if not contents:
            return {
                "error": "The uploaded file is empty."
            }


        # -------------------------
        # Open image
        # -------------------------

        image = Image.open(
            io.BytesIO(contents)
        ).convert("RGB")


        # -------------------------
        # Preprocess image
        # -------------------------

        image_tensor = transform(image)

        image_tensor = image_tensor.unsqueeze(0)

        image_tensor = image_tensor.to(DEVICE)


        # -------------------------
        # Prediction
        # -------------------------

        with torch.no_grad():

            outputs = model(image_tensor)

            probabilities = F.softmax(
                outputs,
                dim=1
            )

            confidence, predicted = torch.max(
                probabilities,
                1
            )


        # -------------------------
        # Get result
        # -------------------------

        predicted_class = CLASS_NAMES[
            predicted.item()
        ]

        confidence_score = (
            confidence.item() * 100
        )


        return {
            "predicted_class": predicted_class,
            "confidence": f"{confidence_score:.2f}%"
        }


    except Exception as e:

        return {
            "error": "Could not process the uploaded image."
        }

