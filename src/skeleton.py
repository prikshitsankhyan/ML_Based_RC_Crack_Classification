"""
=========================================================
Skeletonization Module
Project:
ML Based RC Crack Classification
=========================================================
"""

import cv2
import numpy as np
from skimage.morphology import skeletonize


class CrackSkeleton:

    def __init__(self):
        pass

    def skeletonize(self, binary_image):

        # Convert 255 -> 1
        binary = binary_image > 0

        # Skeletonize
        skeleton = skeletonize(binary)

        # Convert back to uint8
        skeleton = (skeleton * 255).astype(np.uint8)

        return skeleton