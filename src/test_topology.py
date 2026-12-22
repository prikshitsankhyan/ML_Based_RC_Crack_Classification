import cv2
import matplotlib.pyplot as plt

from src.preprocessing import ImagePreprocessor
from src.segmentation import CrackSegmenter
from src.skeleton import CrackSkeleton
from src.topology import TopologyAnalyzer


image_path = "data/Crack/00002.jpg"

processor = ImagePreprocessor()
segmenter = CrackSegmenter()
skeletonizer = CrackSkeleton()
topology = TopologyAnalyzer()

_, _, _, binary = processor.preprocess(image_path)

segmented = segmenter.segment(binary)

skeleton = skeletonizer.skeletonize(segmented)

result = topology.analyze(skeleton)

print("\n====== TOPOLOGY ======\n")

print("Endpoints    :", result["endpoints"])
print("Branch Points:", result["branchpoints"])

plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(skeleton, cmap="gray")
plt.title("Skeleton")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(result["endpoint_image"], cmap="gray")
plt.title("Endpoints")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(result["branch_image"], cmap="gray")
plt.title("Branch Points")
plt.axis("off")

plt.tight_layout()

plt.savefig("results/topology.png")

plt.show()