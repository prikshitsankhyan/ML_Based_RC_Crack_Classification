import matplotlib.pyplot as plt

from src.preprocessing import ImagePreprocessor
from src.segmentation import CrackSegmenter
from src.skeleton import CrackSkeleton

image_path = "data/Crack/00002.jpg"

processor = ImagePreprocessor()
segmenter = CrackSegmenter()
skeletonizer = CrackSkeleton()

original, gray, enhanced, binary = processor.preprocess(image_path)

segmented = segmenter.segment(binary)

skeleton = skeletonizer.skeletonize(segmented)

print("Skeletonization Successful!")

plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(binary, cmap="gray")
plt.title("Binary")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(segmented, cmap="gray")
plt.title("Segmented")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(skeleton, cmap="gray")
plt.title("Skeleton")
plt.axis("off")

plt.tight_layout()

plt.savefig("results/skeleton_result.png", dpi=300)

print("Saved: results/skeleton_result.png")

plt.close()