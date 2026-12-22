import os
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------

df = pd.read_csv("results/features.csv")

os.makedirs("results/analysis", exist_ok=True)

features = [
    "orientation",
    "aspect_ratio",
    "branchpoints",
    "endpoints",
    "length",
    "width",
    "height"
]

print("\n========== FEATURE STATISTICS ==========\n")

for feature in features:

    print(f"{feature.upper()}")

    print(df[feature].describe())

    print("-" * 45)

    plt.figure(figsize=(6,4))

    plt.hist(df[feature], bins=20)

    plt.title(feature)

    plt.xlabel(feature)

    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(f"results/analysis/{feature}.png")

    plt.close()

print("\nAnalysis Complete!")

print("Graphs saved to results/analysis/")