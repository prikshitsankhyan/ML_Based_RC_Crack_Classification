"""
=========================================================
Utility Functions
ML Based RC Beam Crack Classification

Author : Prikshit Sankhyan
=========================================================
"""

import os
from datetime import datetime

import cv2
from PIL import Image
import customtkinter as ctk


# ---------------------------------------------------------
# Load Image
# ---------------------------------------------------------

def load_ctk_image(image_path, size=(450, 300)):

    if image_path is None:
        return None

    if not os.path.exists(image_path):
        return None

    image = cv2.imread(image_path)

    if image is None:
        return None

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image = Image.fromarray(image)

    return ctk.CTkImage(
        light_image=image,
        dark_image=image,
        size=size
    )


# ---------------------------------------------------------
# Display Image
# ---------------------------------------------------------

def display_image(label, image_path, size=(450, 300)):

    img = load_ctk_image(image_path, size)

    if img is None:

        label.configure(
            image=None,
            text="No Image"
        )

        return

    label.configure(
        image=img,
        text=""
    )

    label.image = img


# ---------------------------------------------------------
# Save Report
# ---------------------------------------------------------

def save_report(result):

    os.makedirs("reports", exist_ok=True)

    filename = datetime.now().strftime(
        "reports/Report_%Y%m%d_%H%M%S.txt"
    )

    with open(filename, "w") as f:

        f.write("=" * 60 + "\n")
        f.write("ML Based RC Beam Crack Classification\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"Prediction      : {result['prediction']}\n")
        f.write(f"Confidence      : {result['confidence']:.2f}%\n")
        f.write(f"Orientation     : {result['orientation']:.2f}°\n")
        f.write(f"Crack Type      : {result['crack_type']}\n")
        f.write(f"Processing Time : {result['time']:.2f} sec\n")

    return filename


# ---------------------------------------------------------
# Clear Label
# ---------------------------------------------------------

def clear_label(label):

    label.configure(
        image=None,
        text="No Image"
    )

    label.image = None