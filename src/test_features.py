from src.preprocessing import ImagePreprocessor
from src.segmentation import CrackSegmenter
from src.skeleton import CrackSkeleton
from src.feature_extraction import FeatureExtractor

# ----------------------------------------------------
# Image Path
# ----------------------------------------------------

image_path = "data/Crack/00002.jpg"

# ----------------------------------------------------
# Create Objects
# ----------------------------------------------------

processor = ImagePreprocessor()
segmenter = CrackSegmenter()
skeletonizer = CrackSkeleton()
extractor = FeatureExtractor()

# ----------------------------------------------------
# Run Pipeline
# ----------------------------------------------------

original, gray, enhanced, binary = processor.preprocess(image_path)

segmented = segmenter.segment(binary)

skeleton = skeletonizer.skeletonize(segmented)

features = extractor.extract_features(skeleton)

# ----------------------------------------------------
# Display Features
# ----------------------------------------------------

print("\n========== Crack Features ==========\n")

if features is None:
    print("No crack detected!")

else:

    for key, value in features.items():

        if isinstance(value, float):
            print(f"{key:20}: {value:.2f}")

        else:
            print(f"{key:20}: {value}")