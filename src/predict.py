import os
import torch
from PIL import Image
from torchvision import transforms

from models.classifier import CrackClassifier


# ---------------------------------
# Device
# ---------------------------------

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


# ---------------------------------
# Classes
# ---------------------------------

CLASSES = ["Crack", "No_Crack"]


# ---------------------------------
# Image Transform
# ---------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ---------------------------------
# Load Model
# ---------------------------------

model = CrackClassifier(num_classes=2)

model.load_state_dict(
    torch.load("results/best_model.pth", map_location=device)
)

model.to(device)
model.eval()


# ---------------------------------
# Prediction Function
# ---------------------------------

def predict_image(image_path):

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    image = transform(image)
    image = image.unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = model(image)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, prediction = torch.max(probabilities, 1)

    return {
        "prediction": CLASSES[prediction.item()],
        "confidence": float(confidence.item()),
        "probabilities": probabilities.cpu().numpy()[0]
    }


# ---------------------------------
# Run as standalone program
# ---------------------------------

if __name__ == "__main__":

    print(f"Using Device : {device}")

    image_path = input("\nEnter image path : ")

    result = predict_image(image_path)

    print("\n========== RESULT ==========")
    print("Prediction :", result["prediction"])
    print(f"Confidence : {result['confidence']*100:.2f}%")