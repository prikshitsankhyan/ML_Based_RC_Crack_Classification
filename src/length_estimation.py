import cv2
import numpy as np


class CrackLengthEstimator:

    def __init__(self, scale_factor=0.0715):
        """
        scale_factor:
            millimetres per pixel.

        IMPORTANT:

            For a general-purpose system, this should be
            obtained from a physical calibration reference.
        """
        self.scale = scale_factor

    def estimate(self, skeleton):

        # ---------------------------------------------
        # Convert skeleton to binary
        # ---------------------------------------------
        binary = (skeleton > 0).astype(np.uint8)

        # ---------------------------------------------
        # Find skeleton pixels
        # ---------------------------------------------
        ys, xs = np.where(binary > 0)

        if len(xs) == 0:
            return {
                "length_pixels": 0.0,
                "length_mm": 0.0
            }

        # ---------------------------------------------
        # Calculate connected components
        # ---------------------------------------------
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )

        if num_labels <= 1:
            return {
                "length_pixels": 0.0,
                "length_mm": 0.0
            }

        # ---------------------------------------------
        # Select largest skeleton component
        # ---------------------------------------------
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

        main_component = (
            labels == largest_label
        ).astype(np.uint8)

        ys, xs = np.where(main_component > 0)

        if len(xs) < 2:
            return {
                "length_pixels": 0.0,
                "length_mm": 0.0
            }

        points = set(zip(ys, xs))

        # ---------------------------------------------
        # 8-connected neighbours
        # ---------------------------------------------
        neighbours = [
            (-1, -1),
            (-1,  0),
            (-1,  1),
            ( 0, -1),
            ( 0,  1),
            ( 1, -1),
            ( 1,  0),
            ( 1,  1)
        ]

        # ---------------------------------------------
        # Find endpoints
        # ---------------------------------------------
        endpoints = []

        for y, x in points:

            count = 0

            for dy, dx in neighbours:

                if (y + dy, x + dx) in points:
                    count += 1

            if count == 1:
                endpoints.append((y, x))

        # ---------------------------------------------
        # If endpoints exist, calculate longest path
        # ---------------------------------------------
        if len(endpoints) >= 2:

            best_distance = 0.0

            # For a normal crack there are usually only
            # two endpoints.
            for start in endpoints:

                distances = {start: 0.0}
                visited = set()
                queue = [start]

                while queue:

                    current = queue.pop(0)

                    if current in visited:
                        continue

                    visited.add(current)

                    y, x = current

                    for dy, dx in neighbours:

                        neighbour = (
                            y + dy,
                            x + dx
                        )

                        if neighbour not in points:
                            continue

                        if neighbour in visited:
                            continue

                        if dx != 0 and dy != 0:
                            step = np.sqrt(2.0)
                        else:
                            step = 1.0

                        new_distance = (
                            distances[current] + step
                        )

                        if (
                            neighbour not in distances
                            or new_distance < distances[neighbour]
                        ):
                            distances[neighbour] = new_distance

                        queue.append(neighbour)

                if distances:

                    farthest_distance = max(
                        distances.values()
                    )

                    best_distance = max(
                        best_distance,
                        farthest_distance
                    )

            length_pixels = best_distance

        else:

            # -----------------------------------------
            # Fallback for skeleton without endpoints
            # -----------------------------------------
            length_pixels = float(len(points))

        # ---------------------------------------------
        # Convert to millimetres
        # ---------------------------------------------
        length_mm = (
            length_pixels * self.scale
        )

        return {
            "length_pixels": float(length_pixels),
            "length_mm": float(length_mm)
        }