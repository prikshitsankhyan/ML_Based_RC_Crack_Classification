from src.dataset import CrackDataset

dataset = CrackDataset(
    data_dir="data",
    batch_size=32
)

train_loader, val_loader, test_loader, classes = dataset.get_loaders()

print("\n==============================")
print("DATASET TEST")
print("==============================")

print("Classes:", classes)
print("Train batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Test batches:", len(test_loader))

images, labels = next(iter(train_loader))

print("\nFirst batch:")
print("Image shape :", images.shape)
print("Label shape :", labels.shape)
print("Labels      :", labels[:10])

print("\nDataset test completed successfully.")

