import os
import time
import copy
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    recall_score,
    f1_score
)

from src.dataset import CrackDataset
from models.classifier import CrackClassifier


# ============================================================
# DEVICE
# ============================================================

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print(f"\nUsing Device : {device}")


# ============================================================
# HYPERPARAMETERS
# ============================================================

EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 1e-5

# Class weights
# Crack = 0
# No_Crack = 1
#
# Crack has fewer samples, so give it slightly more importance.

CRACK_WEIGHT = 1.25
NO_CRACK_WEIGHT = 1.00


# ============================================================
# DATASET
# ============================================================

dataset = CrackDataset(
    data_dir="data",
    batch_size=BATCH_SIZE
)

train_loader, val_loader, test_loader, classes = dataset.get_loaders()

print(f"\nClasses : {classes}")
print(f"Training Images   : {len(train_loader.dataset)}")
print(f"Validation Images : {len(val_loader.dataset)}")
print(f"Testing Images    : {len(test_loader.dataset)}")


# ============================================================
# MODEL
# ============================================================

model = CrackClassifier(
    num_classes=len(classes)
)


# ------------------------------------------------------------
# Freeze EfficientNet backbone
# ------------------------------------------------------------

for param in model.model.features.parameters():
    param.requires_grad = False


# ------------------------------------------------------------
# Unfreeze final EfficientNet blocks
# ------------------------------------------------------------

for param in model.model.features[7].parameters():
    param.requires_grad = True

for param in model.model.features[8].parameters():
    param.requires_grad = True


# ------------------------------------------------------------
# Always train classifier
# ------------------------------------------------------------

for param in model.model.classifier.parameters():
    param.requires_grad = True


model = model.to(device)


# ============================================================
# CLASS-WEIGHTED LOSS
# ============================================================

class_weights = torch.tensor(
    [
        CRACK_WEIGHT,
        NO_CRACK_WEIGHT
    ],
    dtype=torch.float32,
    device=device
)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = optim.AdamW(
    filter(
        lambda p: p.requires_grad,
        model.parameters()
    ),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)


# ============================================================
# LEARNING RATE SCHEDULER
# ============================================================

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)


# ============================================================
# HISTORY
# ============================================================

history = {
    "train_loss": [],
    "train_acc": [],
    "val_loss": [],
    "val_acc": [],
    "val_crack_recall": [],
    "val_f1": []
}


# ============================================================
# BEST MODEL
# ============================================================

best_recall = 0.0
best_f1 = 0.0
best_epoch = 0

best_weights = copy.deepcopy(
    model.state_dict()
)

counter = 0
patience = 5

os.makedirs(
    "results",
    exist_ok=True
)


# ============================================================
# TRAINING
# ============================================================

for epoch in range(EPOCHS):

    print("\n" + "=" * 60)
    print(f"Epoch {epoch + 1}/{EPOCHS}")
    print("=" * 60)

    start = time.time()


    # ========================================================
    # TRAIN
    # ========================================================

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = outputs.max(1)

        total += labels.size(0)

        correct += (
            predicted.eq(labels)
        ).sum().item()


    train_loss = (
        running_loss /
        len(train_loader)
    )

    train_acc = (
        100.0 *
        correct /
        total
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    model.eval()

    val_loss = 0.0

    val_predictions = []
    val_labels = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            val_loss += loss.item()

            _, predicted = outputs.max(1)

            val_predictions.extend(
                predicted.cpu().numpy()
            )

            val_labels.extend(
                labels.cpu().numpy()
            )


    val_loss /= len(val_loader)


    # ========================================================
    # VALIDATION METRICS
    # ========================================================

    val_predictions_tensor = torch.tensor(
        val_predictions
    )

    val_labels_tensor = torch.tensor(
        val_labels
    )

    val_correct = (
        val_predictions_tensor ==
        val_labels_tensor
    ).sum().item()

    val_total = len(
        val_labels
    )

    val_acc = (
        100.0 *
        val_correct /
        val_total
    )


    # --------------------------------------------------------
    # Crack Recall
    #
    # labels:
    # 0 = Crack
    # 1 = No_Crack
    # --------------------------------------------------------

    crack_recall = recall_score(
        val_labels,
        val_predictions,
        pos_label=0,
        zero_division=0
    )


    # --------------------------------------------------------
    # Macro F1
    # --------------------------------------------------------

    val_f1 = f1_score(
        val_labels,
        val_predictions,
        average="macro",
        zero_division=0
    )


    # ========================================================
    # SCHEDULER
    # ========================================================

    scheduler.step(
        crack_recall
    )


    # ========================================================
    # SAVE HISTORY
    # ========================================================

    history["train_loss"].append(
        train_loss
    )

    history["train_acc"].append(
        train_acc
    )

    history["val_loss"].append(
        val_loss
    )

    history["val_acc"].append(
        val_acc
    )

    history["val_crack_recall"].append(
        crack_recall
    )

    history["val_f1"].append(
        val_f1
    )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(
        f"Train Loss       : {train_loss:.4f}"
    )

    print(
        f"Train Accuracy   : {train_acc:.2f}%"
    )

    print(
        f"Validation Loss  : {val_loss:.4f}"
    )

    print(
        f"Validation Acc   : {val_acc:.2f}%"
    )

    print(
        f"Crack Recall     : {crack_recall * 100:.2f}%"
    )

    print(
        f"Macro F1         : {val_f1 * 100:.2f}%"
    )

    print(
        f"Learning Rate    : "
        f"{optimizer.param_groups[0]['lr']:.7f}"
    )


    # ========================================================
    # BEST MODEL
    # ========================================================

    # We prioritize Crack Recall because missing a crack
    # is more important for this project.

    if crack_recall > best_recall:

        best_recall = crack_recall

        best_f1 = val_f1

        best_epoch = epoch + 1

        best_weights = copy.deepcopy(
            model.state_dict()
        )

        torch.save(
            best_weights,
            "results/best_model.pth"
        )

        counter = 0

        print(
            "\nBest model saved "
            "(based on Crack Recall)."
        )

    else:

        counter += 1

        print(
            f"No improvement "
            f"({counter}/{patience})"
        )


    # ========================================================
    # EARLY STOPPING
    # ========================================================

    if counter >= patience:

        print(
            "\nEarly stopping triggered."
        )

        break


    print(
        f"Epoch Time : "
        f"{time.time() - start:.1f} sec"
    )


# ============================================================
# LOAD BEST MODEL
# ============================================================

model.load_state_dict(
    best_weights
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

torch.save(
    model.state_dict(),
    "results/final_model.pth"
)


torch.save(
    {
        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "best_accuracy":
            best_recall,

        "best_recall":
            best_recall,

        "best_f1":
            best_f1,

        "best_epoch":
            best_epoch,

        "classes":
            classes
    },
    "results/checkpoint.pth"
)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

pd.DataFrame(
    history
).to_csv(
    "results/training_history.csv",
    index=False
)


# ============================================================
# TRAINING LOSS GRAPH
# ============================================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    history["train_loss"],
    label="Training"
)

plt.plot(
    history["val_loss"],
    label="Validation"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "results/training_loss.png"
)

plt.close()


# ============================================================
# VALIDATION ACCURACY GRAPH
# ============================================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    history["train_acc"],
    label="Training"
)

plt.plot(
    history["val_acc"],
    label="Validation"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "results/validation_accuracy.png"
)

plt.close()


# ============================================================
# CRACK RECALL GRAPH
# ============================================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    [
        x * 100
        for x in history["val_crack_recall"]
    ],
    label="Crack Recall"
)

plt.xlabel("Epoch")
plt.ylabel("Crack Recall (%)")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "results/crack_recall.png"
)

plt.close()


# ============================================================
# FINAL VALIDATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

print(
    f"Best Crack Recall : "
    f"{best_recall * 100:.2f}%"
)

print(
    f"Best Macro F1     : "
    f"{best_f1 * 100:.2f}%"
)

print(
    f"Best Epoch        : "
    f"{best_epoch}"
)

print(
    "Best Model        : "
    "results/best_model.pth"
)

print(
    "History           : "
    "results/training_history.csv"
)

print(
    "Loss Plot         : "
    "results/training_loss.png"
)

print(
    "Accuracy Plot     : "
    "results/validation_accuracy.png"
)

print(
    "Crack Recall Plot : "
    "results/crack_recall.png"
)