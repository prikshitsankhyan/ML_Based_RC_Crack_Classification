import pandas as pd

from src.pseudo_label import PseudoLabelGenerator

# ------------------------------------

input_csv = "results/features.csv"
output_csv = "results/labeled_features.csv"

# ------------------------------------

labeler = PseudoLabelGenerator()

df = pd.read_csv(input_csv)

labels = []

for _, row in df.iterrows():

    label = labeler.classify(
        orientation=row["orientation"],
        aspect_ratio=row["aspect_ratio"],
        branchpoints=row["branchpoints"]
    )

    labels.append(label)

df["label"] = labels

df.to_csv(
    output_csv,
    index=False
)

print("\n=====================================")
print("Dataset Labeling Complete")
print("Images :", len(df))
print("Saved :", output_csv)
print("=====================================\n")

print(df["label"].value_counts())