"""
=========================================================
Pipeline Module
ML Based RC Beam Crack Classification

Author : Prikshit Sankhyan
=========================================================
"""

import os
import time
import math
from unittest import result
import cv2
import numpy as np

from src import segmentation, skeleton

try:
    from src.predict import predict_image
    from src.preprocessing import ImagePreprocessor
    from src.segmentation import CrackSegmenter
    from src.skeleton import CrackSkeleton
    from src.orientation import OrientationAnalyzer
    from src.crack_type import classify_crack
    from src.width_estimation import CrackWidthEstimator
    from src.length_estimation import CrackLengthEstimator
except ModuleNotFoundError:
    from predict import predict_image
    from preprocessing import ImagePreprocessor
    from segmentation import CrackSegmenter
    from skeleton import CrackSkeleton
    from orientation import OrientationAnalyzer
    from crack_type import classify_crack
    from width_estimation import CrackWidthEstimator
    from length_estimation import CrackLengthEstimator

# =========================================================
# Directories
# =========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)


# =========================================================
# Save Image
# =========================================================

def save_image(filename, image):

    path = os.path.join(RESULTS_DIR, filename)

    cv2.imwrite(path, image)

    return path


# =========================================================
# Draw Final Annotation
# =========================================================

def create_annotation(
    image,
    prediction,
    confidence,
    orientation,
    crack_type,
    average_width,
    maximum_width,
    minimum_width,
    crack_length
):

    annotated = image.copy()

    h, w = annotated.shape[:2]

    # ------------------------------
    # Status Badge
    # ------------------------------

    font = cv2.FONT_HERSHEY_SIMPLEX

    if prediction == "Crack":

        color = (0, 0, 255)      # Red
        text = "CRACK DETECTED"

    else:

        color = (0, 180, 0)      # Green
        text = "NO CRACK"

    (tw, th), _ = cv2.getTextSize(
        text,
        font,
        0.8,
        2
    )

    padding = 12

    cv2.rectangle(
        annotated,
        (15, 15),
        (15 + tw + padding * 2, 15 + th + padding * 2),
        (255, 255, 255),
        -1
    )

    cv2.rectangle(
        annotated,
        (15, 15),
        (15 + tw + padding * 2, 15 + th + padding * 2),
        color,
        2
    )

    cv2.putText(
        annotated,
        text,
        (15 + padding, 15 + th + padding - 2),
        font,
        0.8,
        color,
        2
    )

    # ------------------------------
    # Orientation Line
    # ------------------------------

    center = (w // 2, h // 2)

    length = min(h, w) // 4

    angle = math.radians(orientation)

    x2 = int(center[0] + length * math.cos(angle))
    y2 = int(center[1] + length * math.sin(angle))

    cv2.line(
        annotated,
        center,
        (x2, y2),
        (0, 0, 255),
        4
    )

    cv2.circle(
        annotated,
        center,
        7,
        (255, 0, 0),
        -1
    )
    # ---------------------------------------
# Analysis Information
# ---------------------------------------

    info = [

        f"Prediction : {prediction}",

        f"Confidence : {confidence:.2f}%",

        f"Orientation : {orientation:.2f}°",

        f"Crack Type : {crack_type}",

        f"Avg Width : {average_width:.2f} mm",

        f"Max Width : {maximum_width:.2f} mm",

        f"Min Width : {minimum_width:.2f} mm",

        f"Length : {crack_length:.2f} mm",

    ]

    x = 20
    y = 90

    for text in info:

        cv2.putText(
        annotated,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (40, 40, 40),
        2
    )

    y += 28

    return annotated


# =========================================================
# Main Pipeline
# =========================================================

def run_pipeline(image_path):

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found : {image_path}")

    start = time.time()

    # -----------------------------------------------------
    # Classification
    # -----------------------------------------------------

    prediction_result = predict_image(image_path)

    prediction = prediction_result["prediction"]
    confidence = prediction_result["confidence"] * 100

    # -----------------------------------------------------
    # No Crack
    # -----------------------------------------------------

    if prediction == "No_Crack":

        elapsed = time.time() - start

        return {

            "prediction": prediction,

            "confidence": confidence,

            "orientation": 0,

            "crack_type": "No Crack",

            "original": image_path,

            "segmentation": None,

            "skeleton": None,

            "final": image_path,

            "time": elapsed,
            "average_width": 0.0,
            "maximum_width": 0.0,
            "minimum_width": 0.0,
            "crack_length": 0.0
        }
    # -----------------------------------------------------
    # Preprocessing
    # -----------------------------------------------------

    preprocessor = ImagePreprocessor()

    original, gray, enhanced, binary = preprocessor.preprocess(
        image_path
    )

    save_image("1_original.png", original)
    save_image("2_gray.png", gray)
    save_image("3_enhanced.png", enhanced)
    save_image("4_binary.png", binary)

    # -----------------------------------------------------
    # Segmentation
    # -----------------------------------------------------

    segmenter = CrackSegmenter()

    segmentation = segmenter.segment(binary)

    segmentation_path = save_image(
        "5_segmentation.png",
        segmentation
    )

    # -----------------------------------------------------
    # Skeleton
    # -----------------------------------------------------

    skeletonizer = CrackSkeleton()

    skeleton = skeletonizer.skeletonize(segmentation)

    skeleton_path = save_image(
        "6_skeleton.png",
        skeleton
    )
    # ----------------------------------------------------
    # Crack Width Estimation
    # ----------------------------------------------------

    width_estimator = CrackWidthEstimator(
        scale_factor=0.455

    )

    width_result = width_estimator.estimate(
        segmentation,
        skeleton
    )

    average_width = width_result["average_width"]
    maximum_width = width_result["maximum_width"]
    minimum_width = width_result["minimum_width"]
    # ----------------------------------------------------
    # Crack Length Estimation
    # ----------------------------------------------------

    length_estimator = CrackLengthEstimator(
    scale_factor=0.14577

    )

    length_result = length_estimator.estimate(
    skeleton
)

    print("LENGTH RESULT:", length_result)

    crack_length = length_result["length_mm"]
    # -----------------------------------------------------
    # Orientation
    # -----------------------------------------------------

    analyzer = OrientationAnalyzer()

    orientation_result = analyzer.analyze(skeleton)

    if orientation_result is None:

        elapsed = time.time() - start

        final_path = save_image(
            "final_prediction.png",
            original
        )

        return {

            

            "prediction": prediction,

            "confidence": confidence,

            "orientation": 0,

            "crack_type": "Unknown",

            "average_width": average_width,

            "maximum_width": maximum_width,

            "minimum_width": minimum_width,

            "crack_length": crack_length,

            "original": image_path,

            "segmentation": segmentation_path,

            "skeleton": skeleton_path,

            "final": final_path,

            "time": elapsed


}

        

    orientation = orientation_result["global_orientation"]

    # -----------------------------------------------------
    # Crack Type
    # -----------------------------------------------------

    crack_result = classify_crack(orientation)

    crack_type = crack_result["crack_type"]

    # -----------------------------------------------------
    # Final Image
    # -----------------------------------------------------

    annotated = create_annotation(
        original,
        prediction,
        confidence,
        orientation,
        crack_type,
        average_width,
        maximum_width,
        minimum_width,
        crack_length
)

    final_path = save_image(
        "final_prediction.png",
        annotated
    )

    elapsed = time.time() - start

    return {

       

            "prediction": prediction,

            "confidence": confidence,

            "orientation": orientation,

            "crack_type": crack_type,

            "average_width": average_width,

            "maximum_width": maximum_width,

            "minimum_width": minimum_width,

            "crack_length": crack_length,

            "original": image_path,

            "segmentation": segmentation_path,

            "skeleton": skeleton_path,

            "final": final_path,

            "time": elapsed

}
    


# =========================================================
# Standalone Testing
# =========================================================

def main():

    print("=" * 60)
    print("ML Based RC Beam Crack Classification")
    print("=" * 60)

    image_path = input("\nEnter image path : ").strip()

    try:

        result = run_pipeline(image_path)

        print("\n========== RESULT ==========")

        print(f"Prediction      : {result['prediction']}")
        print(f"Confidence      : {result['confidence']:.2f}%")
        print(f"Orientation     : {result['orientation']:.2f}°")
        print(f"Crack Type      : {result['crack_type']}")
        print(f"Average Width   : {result['average_width']:.2f} mm")
        print(f"Maximum Width   : {result['maximum_width']:.2f} mm")
        print(f"Minimum Width   : {result['minimum_width']:.2f} mm")
        print(f"Time            : {result['time']:.2f} sec")
        print(f"Crack Length    : {result['crack_length']:.2f} mm")
        print("\nImages saved inside:")
        print(RESULTS_DIR)

    except Exception as e:

        print("\nERROR:")
        print(e)


if __name__ == "__main__":
    main()