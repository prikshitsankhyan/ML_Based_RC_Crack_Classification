import cv2
import numpy as np


class CrackWidthEstimator:

    def __init__(self, scale_factor=0.455):
        """
        millimetres per effective mask pixel.

        IMPORTANT:
            This is currently an experimental calibration
            based on the supplied ground-truth image.

            A physical calibration reference should be used
            for final measurements.
        """
        self.scale = scale_factor

    def estimate(self, segmentation, skeleton):

        # ---------------------------------------------
        # Convert segmentation to binary
        # ---------------------------------------------
        binary = (
            segmentation > 0
        ).astype(np.uint8)

        # ---------------------------------------------
        # Remove tiny isolated noise
        # ---------------------------------------------
        kernel = np.ones((3, 3), np.uint8)

        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            kernel
        )

        # ---------------------------------------------
        # Fill small gaps
        # ---------------------------------------------
        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel
        )

        # ---------------------------------------------
        # Distance transform
        # ---------------------------------------------
        distance = cv2.distanceTransform(
            binary,
            cv2.DIST_L2,
            5
        )

        # ---------------------------------------------
        # Skeleton
        # ---------------------------------------------
        skeleton_binary = (
            skeleton > 0
        ).astype(np.uint8)

        ys, xs = np.where(
            skeleton_binary > 0
        )

        if len(xs) == 0:

            return {
                "average_width": 0.0,
                "maximum_width": 0.0,
                "minimum_width": 0.0,
                "width_map": None
            }

        # ---------------------------------------------
        # Calculate widths
        # ---------------------------------------------
        widths_px = []

        width_map = np.zeros_like(
            distance,
            dtype=np.float32
        )

        for y, x in zip(ys, xs):

            radius = distance[y, x]

            if radius <= 0:
                continue

            width_px = 2.0 * radius

            # Ignore extremely small values
            if width_px < 1.0:
                continue

            widths_px.append(width_px)

            width_map[y, x] = (
                width_px * self.scale
            )

        if len(widths_px) == 0:

            return {
                "average_width": 0.0,
                "maximum_width": 0.0,
                "minimum_width": 0.0,
                "width_map": None
            }

        widths_px = np.asarray(
            widths_px,
            dtype=np.float32
        )

        # ---------------------------------------------
        # Remove extreme outliers
        # ---------------------------------------------
        low = np.percentile(
            widths_px,
            5
        )

        high = np.percentile(
            widths_px,
            95
        )

        robust_widths = widths_px[
            (widths_px >= low) &
            (widths_px <= high)
        ]

        if len(robust_widths) == 0:
            robust_widths = widths_px

        # ---------------------------------------------
        # Convert to millimetres
        # ---------------------------------------------
        widths_mm = (
            robust_widths * self.scale
        )

        # ---------------------------------------------
        # Statistics
        # ---------------------------------------------
        average_width = float(
            np.mean(widths_mm)
        )

        minimum_width = float(
            np.percentile(
                widths_mm,
                5
            )
        )

        maximum_width = float(
            np.percentile(
                widths_mm,
                95
            )
        )

        return {

            "average_width":
                average_width,

            "maximum_width":
                maximum_width,

            "minimum_width":
                minimum_width,

            "width_map":
                width_map
        }