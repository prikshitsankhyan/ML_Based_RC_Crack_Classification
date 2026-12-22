"""
=========================================================
Feature Extraction Module
Project:
ML Based RC Crack Classification
=========================================================
"""

import cv2
import numpy as np
from sklearn.decomposition import PCA


class FeatureExtractor:

    def __init__(self):
        pass

    # ---------------------------------------------------
    # Count neighbours of a skeleton pixel
    # ---------------------------------------------------

    def _count_neighbours(self, image, y, x):

        roi = image[y-1:y+2, x-1:x+2]

        return np.sum(roi > 0) - 1

    # ---------------------------------------------------
    # Main Feature Extraction
    # ---------------------------------------------------

    def extract_features(self, skeleton):

        features = {}

        y, x = np.where(skeleton > 0)

        if len(x) < 2:
            return None

        # --------------------------------------------
        # Skeleton Length
        # --------------------------------------------

        features["length"] = len(x)

        # --------------------------------------------
        # Bounding Box
        # --------------------------------------------

        x_min = np.min(x)
        x_max = np.max(x)

        y_min = np.min(y)
        y_max = np.max(y)

        width = x_max - x_min + 1
        height = y_max - y_min + 1

        features["width"] = width
        features["height"] = height
        features["aspect_ratio"] = width / height

        # --------------------------------------------
        # PCA Orientation
        # --------------------------------------------

        points = np.column_stack((x, y))

        pca = PCA(n_components=2)
        pca.fit(points)

        direction = pca.components_[0]

        angle = np.degrees(
            np.arctan2(direction[1], direction[0])
        )

        if angle < 0:
            angle += 180

        features["orientation"] = angle

        # --------------------------------------------
        # End Points & Branch Points
        # --------------------------------------------

        endpoints = 0
        branchpoints = 0

        h, w = skeleton.shape

        for yy in range(1, h - 1):
            for xx in range(1, w - 1):

                if skeleton[yy, xx] == 0:
                    continue

                neighbours = self._count_neighbours(
                    skeleton,
                    yy,
                    xx
                )

                if neighbours == 1:
                    endpoints += 1

                elif neighbours >= 3:
                    branchpoints += 1

        features["endpoints"] = endpoints
        features["branchpoints"] = branchpoints

        return features