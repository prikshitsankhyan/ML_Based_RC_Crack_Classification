import matplotlib.pyplot as plt

from src.preprocessing import ImagePreprocessor
from src.segmentation import CrackSegmenter
from src.skeleton import CrackSkeleton
from src.orientation import OrientationAnalyzer


image_path = "data/Crack/00002.jpg"

processor = ImagePreprocessor()
segmenter = CrackSegmenter()
skeletonizer = CrackSkeleton()
orientation = OrientationAnalyzer()

_, _, _, binary = processor.preprocess(image_path)

segmented = segmenter.segment(binary)

skeleton = skeletonizer.skeletonize(segmented)

result = orientation.analyze(skeleton)

print("\n===== ORIENTATION =====\n")

print("Global Orientation:",
      round(result["global_orientation"],2))

print("Number of Local Angles:",
      len(result["local_orientations"]))

plt.figure(figsize=(8,4))

plt.hist(
    result["local_orientations"],
    bins=18
)

plt.xlabel("Orientation (Degrees)")
plt.ylabel("Frequency")
plt.title("Local Orientation Histogram")

plt.tight_layout()

plt.savefig("results/orientation_histogram.png")

plt.show()