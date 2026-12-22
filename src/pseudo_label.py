"""
=========================================================
Pseudo Label Generator
Project:
ML Based RC Crack Classification
=========================================================
"""


class PseudoLabelGenerator:

    def __init__(self):
        pass

    def classify(self, orientation, aspect_ratio, branchpoints):

        # -------------------------
        # FLEXURAL
        # -------------------------
        if 80 <= orientation <= 110:

            if branchpoints <= 2:
                return "Flexural"

            return "Flexural-Shear"

        # -------------------------
        # SHEAR
        # -------------------------
        elif 30 <= orientation <= 70:

            if branchpoints <= 2:
                return "Shear"

            return "Flexural-Shear"

        # -------------------------
        # CORROSION
        # -------------------------
        elif branchpoints >= 5:

            return "Corrosion"

        # -------------------------
        # UNKNOWN
        # -------------------------
        return "Unknown"