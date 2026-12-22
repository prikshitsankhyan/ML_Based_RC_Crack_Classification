from src.preprocessing import ImagePreprocessor
from src.segmentation import CrackSegmenter
from src.skeleton import CrackSkeleton
from src.advanced_features import AdvancedFeatureExtractor

image_path = "data/Crack/00002.jpg"

processor = ImagePreprocessor()
segmenter = CrackSegmenter()
skeletonizer = CrackSkeleton()
extractor = AdvancedFeatureExtractor()

_, _, _, binary = processor.preprocess(image_path)

segmented = segmenter.segment(binary)

skeleton = skeletonizer.skeletonize(segmented)

features = extractor.extract(segmented, skeleton)

print("\n========== ADVANCED FEATURES ==========\n")

for key, value in features.items():
    print(f"{key:25}: {value}")