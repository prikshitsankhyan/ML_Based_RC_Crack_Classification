def classify_crack(angle):

    # Normalize angle to 0–90°
    if angle > 90:
        angle = 180 - angle

    if 0 <= angle < 20:
        crack_type = "Horizontal Crack"

    elif 20 <= angle < 50:
        crack_type = "Shear Crack"

    elif 50 <= angle < 75:
        crack_type = "Flexure-Shear Crack"

    elif 75 <= angle <= 90:
        crack_type = "Flexural Crack"

    else:
        crack_type = "Unknown Crack"

    return {
        "angle": angle,
        "crack_type": crack_type
    }