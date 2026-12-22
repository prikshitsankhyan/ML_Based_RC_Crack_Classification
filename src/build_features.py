import os
import pandas as pd

from src.preprocessing import ImagePreprocessor
from src.segmentation import CrackSegmenter
from src.skeleton import CrackSkeleton
from src.feature_extraction import FeatureExtractor
from src.topology import TopologyAnalyzer

# --------------------------------------------------

IMAGE_FOLDER = "data/Crack"

# --------------------------------------------------

processor = ImagePreprocessor()
segmenter = CrackSegmenter()
skeletonizer = CrackSkeleton()
extractor = FeatureExtractor()
topology = TopologyAnalyzer()

rows = []

images = sorted(os.listdir(IMAGE_FOLDER))

for image_name in images:

    if not image_name.lower().endswith(".jpg"):
        continue

    image_path = os.path.join(
        IMAGE_FOLDER,
        image_name
    )

    try:

        _, _, _, binary = processor.preprocess(image_path)

        segmented = segmenter.segment(binary)

        skeleton = skeletonizer.skeletonize(segmented)

        features = extractor.extract_features(skeleton)

        if features is None:
            continue

        topo = topology.analyze(skeleton)

        rows.append({

            "image": image_name,

            "length": features["length"],

            "width": features["width"],

            "height": features["height"],

            "aspect_ratio": features["aspect_ratio"],

            "orientation": features["orientation"],

            "endpoints": topo["endpoints"],

            "branchpoints": topo["branchpoints"]

        })

    except Exception as e:

        print(image_name, e)

df = pd.DataFrame(rows)

os.makedirs("results", exist_ok=True)

df.to_csv(
    "results/features.csv",
    index=False
)

print("\n===================================")
print("Feature Extraction Complete")
print("Images Processed :", len(df))
print("Saved :", "results/features.csv")
print("===================================")