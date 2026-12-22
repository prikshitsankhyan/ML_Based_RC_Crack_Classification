"""
=========================================================
Topology Analysis Module
Project:
ML Based RC Crack Classification
=========================================================
"""

import numpy as np
import cv2


class TopologyAnalyzer:

    def __init__(self):
        pass

    def _count_neighbours(self, image, y, x):

        roi = image[y-1:y+2, x-1:x+2]

        return np.sum(roi > 0) - 1

    def analyze(self, skeleton):

        endpoints = np.zeros_like(skeleton)
        branchpoints = np.zeros_like(skeleton)

        h, w = skeleton.shape

        # ---------------------------------------
        # Detect endpoint & branch pixels
        # ---------------------------------------

        for y in range(1, h-1):

            for x in range(1, w-1):

                if skeleton[y, x] == 0:
                    continue

                neighbours = self._count_neighbours(
                    skeleton,
                    y,
                    x
                )

                if neighbours == 1:
                    endpoints[y, x] = 255

                elif neighbours >= 3:
                    branchpoints[y, x] = 255

        # ---------------------------------------
        # Merge neighbouring branch pixels
        # ---------------------------------------

        num_labels, labels = cv2.connectedComponents(branchpoints)

        branch_count = max(0, num_labels - 1)

        endpoint_count = np.count_nonzero(endpoints)

        return {

            "endpoints": endpoint_count,

            "branchpoints": branch_count,

            "endpoint_image": endpoints,

            "branch_image": branchpoints
        }