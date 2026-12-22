import matplotlib.pyplot as plt

from src.preprocessing import ImagePreprocessor
from src.segmentation import CrackSegmenter

# Load image
processor = ImagePreprocessor()
segmenter = CrackSegmenter()

image_path = "data/Crack/00002.jpg"

original, gray, enhanced, binary = processor.preprocess(image_path)

segmented = segmenter.segment(binary)

print("Segmentation Successful!")
print("Binary Shape     :", binary.shape)
print("Segmented Shape  :", segmented.shape)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(binary, cmap="gray")
plt.title("Before Segmentation")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(segmented, cmap="gray")
plt.title("After Segmentation")
plt.axis("off")

plt.tight_layout()

plt.savefig("results/segmentation_result.png", dpi=300)
print("Saved: results/segmentation_result.png")

plt.close()