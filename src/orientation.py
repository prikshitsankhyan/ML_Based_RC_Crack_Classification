"""
=========================================================
Orientation Analysis Module
Project:
ML Based RC Crack Classification
=========================================================
"""

import numpy as np
import cv2


class OrientationAnalyzer:

    def __init__(self):
        pass

    def analyze(self, skeleton):

        # Ensure numeric input
        skeleton = np.asarray(
            skeleton,
            dtype=np.uint8
        )


        # Find skeleton points
        y, x = np.where(
            skeleton > 0
        )


        if len(x) < 2:

            return None


        # Points (x,y)
        points = np.column_stack(
            (
                x.astype(float),
                y.astype(float)
            )
        )


        # ----------------------------------------
        # Global Orientation (PCA)
        # ----------------------------------------

        mean = np.mean(
            points,
            axis=0
        )


        centered = points - mean


        covariance = np.cov(
            centered.T
        )


        # Safety check
        if covariance.shape != (2,2):

            return None


        eigenvalues, eigenvectors = np.linalg.eigh(
            covariance
        )


        direction = eigenvectors[
            :,
            np.argmax(eigenvalues)
        ]


        dx = float(
            direction[0]
        )

        dy = float(
            direction[1]
        )


        angle = np.degrees(
            np.arctan2(
                dy,
                dx
            )
        )


        if angle < 0:

            angle += 180



        # ----------------------------------------
        # Local Orientation
        # ----------------------------------------

        local_angles = []


        for i in range(
            len(points)-5
        ):


            p1 = points[i]

            p2 = points[i+5]


            dx = float(
                p2[0]-p1[0]
            )


            dy = float(
                p2[1]-p1[1]
            )


            theta = np.degrees(
                np.arctan2(
                    dy,
                    dx
                )
            )


            if theta < 0:

                theta += 180


            local_angles.append(
                theta
            )


        return {

            "global_orientation": float(angle),

            "local_orientations": local_angles

        }