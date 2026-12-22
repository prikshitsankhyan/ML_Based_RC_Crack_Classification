from src.dataset import CrackDataset

dataset = CrackDataset()

train_loader, val_loader, test_loader, classes = dataset.get_loaders()

print("\n========== DATASET ==========\n")

print("Classes:", classes)

print("Training Images  :", len(train_loader.dataset))
print("Validation Images:", len(val_loader.dataset))
print("Testing Images   :", len(test_loader.dataset))

images, labels = next(iter(train_loader))

print("\nBatch Shape:", images.shape)
print("Labels:", labels)