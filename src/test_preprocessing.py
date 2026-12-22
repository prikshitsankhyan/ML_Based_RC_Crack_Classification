import os
import matplotlib.pyplot as plt

from src.preprocessing import ImagePreprocessor
# -----------------------------
# Image Path
# -----------------------------

image_path = "data/Crack/00002.jpg"

print("Current Working Directory:", os.getcwd())
print("Image Exists:", os.path.exists(image_path))

# -----------------------------
# Create Preprocessor
# -----------------------------

processor = ImagePreprocessor()

# -----------------------------
# Process Image
# -----------------------------

original, gray, enhanced, processed = processor.preprocess(image_path)

print("\nImage Loaded Successfully!")
print("Original Shape :", original.shape)
print("Gray Shape     :", gray.shape)
print("Enhanced Shape :", enhanced.shape)
print("Processed Shape:", processed.shape)

# -----------------------------
# Display Results
# -----------------------------

plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(original[:, :, ::-1])
plt.title("Original")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(enhanced, cmap="gray")
plt.title("CLAHE")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(processed, cmap="gray")
plt.title("Processed")
plt.axis("off")

plt.tight_layout()
plt.show()