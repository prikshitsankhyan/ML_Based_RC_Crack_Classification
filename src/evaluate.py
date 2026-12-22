import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from models.classifier import CrackClassifier
from src.dataset import CrackDataset


# -----------------------------
# Device
# -----------------------------
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Using Device :", device)


# -----------------------------
# Dataset
# -----------------------------
dataset = CrackDataset()

train_loader, val_loader, test_loader, classes = dataset.get_loaders()


# -----------------------------
# Load Model
# -----------------------------
model = CrackClassifier(num_classes=len(classes))

model.load_state_dict(
    torch.load(
        "results/best_model.pth",
        map_location=device
    )
)

model.to(device)
model.eval()


# -----------------------------
# Prediction
# -----------------------------
all_labels = []
all_predictions = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, preds = torch.max(outputs, 1)

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(preds.cpu().numpy())


# -----------------------------
# Metrics
# -----------------------------
accuracy = accuracy_score(all_labels, all_predictions)

print("\n========== TEST RESULTS ==========\n")

print(f"Test Accuracy : {accuracy*100:.2f}%")

print("\nClassification Report\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=classes
    )
)


# -----------------------------
# Confusion Matrix
# -----------------------------
cm = confusion_matrix(
    all_labels,
    all_predictions
)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig("results/confusion_matrix.png")

plt.show()

print("\nConfusion Matrix saved to:")
print("results/confusion_matrix.png")