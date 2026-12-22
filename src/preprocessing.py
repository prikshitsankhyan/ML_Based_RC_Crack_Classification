import cv2
import numpy as np


class ImagePreprocessor:

    def __init__(self):
        pass

    def preprocess(self, image_path):

        # ----------------------------------------
        # Read image
        # ----------------------------------------

        image = cv2.imread(image_path)

        if image is None:
            raise FileNotFoundError(
                f"Cannot read image: {image_path}"
            )

        # ----------------------------------------
        # Grayscale
        # ----------------------------------------

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        # ----------------------------------------
        # Gaussian Blur
        # ----------------------------------------

        blur = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        # ----------------------------------------
        # CLAHE
        # ----------------------------------------

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        enhanced = clahe.apply(blur)

        # ==================================================
        # EXISTING MASK
        # Used for crack detection / skeleton / length
        # ==================================================

        binary = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        9
        )
        

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (3, 3)
        )

        processed = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            kernel
        )

        # ==================================================
        # WIDTH MASK
        # Detect dark crack + surrounding damaged region
        # ==================================================

        width_blur = cv2.GaussianBlur(
            enhanced,
            (7, 7),
            0
        )

        # Black-hat operation:
        # detects dark regions surrounded by brighter concrete

        blackhat_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (25, 25)
        )

        blackhat = cv2.morphologyEx(
            width_blur,
            cv2.MORPH_BLACKHAT,
            blackhat_kernel
        )

        # Normalize contrast

        blackhat = cv2.normalize(
            blackhat,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        # Threshold dark crack response

        _, width_mask = cv2.threshold(
            blackhat,
            25,
            255,
            cv2.THRESH_BINARY
        )

        # ----------------------------------------
        # Remove tiny noise
        # ----------------------------------------

        width_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (3, 3)
        )

        width_mask = cv2.morphologyEx(
            width_mask,
            cv2.MORPH_OPEN,
            width_kernel
        )

        # ----------------------------------------
        # Fill small gaps
        # ----------------------------------------

        width_mask = cv2.morphologyEx(
            width_mask,
            cv2.MORPH_CLOSE,
            width_kernel
        )

        return (
            image,
            gray,
            enhanced,
            processed,
        )