import cv2
import numpy as np


class AdvancedFeatureExtractor:

    def __init__(self):
        pass

    def extract(self, binary, skeleton):

        features = {}

        # ----------------------------
        # Crack Area
        # ----------------------------

        crack_area = np.count_nonzero(binary)

        features["crack_area"] = int(crack_area)

        # ----------------------------
        # Skeleton Length
        # ----------------------------

        skeleton_length = np.count_nonzero(skeleton)

        features["skeleton_length"] = int(skeleton_length)

        # ----------------------------
        # Average Width
        # ----------------------------

        if skeleton_length == 0:

            avg_width = 0

        else:

            avg_width = crack_area / skeleton_length

        features["average_width"] = round(avg_width, 2)

        # ----------------------------
        # Crack Density
        # ----------------------------

        total_pixels = binary.shape[0] * binary.shape[1]

        density = crack_area / total_pixels

        features["density"] = round(density, 4)

        # ----------------------------
        # Connected Components
        # ----------------------------

        n_labels, labels = cv2.connectedComponents(binary)

        features["components"] = n_labels - 1

        # ----------------------------
        # Largest Contour
        # ----------------------------

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) == 0:

            features["perimeter"] = 0
            features["solidity"] = 0
            features["extent"] = 0
            features["bounding_box_area"] = 0
            features["circularity"] = 0

            return features

        contour = max(contours, key=cv2.contourArea)

        area = cv2.contourArea(contour)

        perimeter = cv2.arcLength(contour, True)

        x, y, w, h = cv2.boundingRect(contour)

        bbox_area = w * h

        hull = cv2.convexHull(contour)

        hull_area = cv2.contourArea(hull)

        if hull_area == 0:
            solidity = 0
        else:
            solidity = area / hull_area

        if bbox_area == 0:
            extent = 0
        else:
            extent = area / bbox_area

        if perimeter == 0:
            circularity = 0
        else:
            circularity = 4 * np.pi * area / (perimeter ** 2)

        features["perimeter"] = round(perimeter, 2)
        features["solidity"] = round(solidity, 3)
        features["extent"] = round(extent, 3)
        features["bounding_box_area"] = int(bbox_area)
        features["circularity"] = round(circularity, 3)

        return features