import cv2
import numpy as np


class CrackSegmenter:

    def __init__(self):
        pass

    def segment(self, binary_image):

        # ----------------------------------------
        # Remove small noise
        # ----------------------------------------

        kernel = np.ones((3, 3), np.uint8)

        cleaned = cv2.morphologyEx(
            binary_image,
            cv2.MORPH_OPEN,
            kernel
        )

        # ----------------------------------------
        # Fill small gaps
        # ----------------------------------------

        cleaned = cv2.morphologyEx(
            cleaned,
            cv2.MORPH_CLOSE,
            kernel
        )

        # ----------------------------------------
        # Connected Components
        # ----------------------------------------

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            cleaned,
            connectivity=8
        )

        output = np.zeros_like(cleaned)

        # Ignore background (label 0)
        if num_labels > 1:

            largest_label = 1 + np.argmax(
                stats[1:, cv2.CC_STAT_AREA]
            )

            output[labels == largest_label] = 255

        return output