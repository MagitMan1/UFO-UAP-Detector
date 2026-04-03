"""
analysis/shape.py

Analyses the visual shape of a detected object's bounding-box crop.
Returns a shape label and an anomaly score contribution.
"""

import logging
import math
from typing import Tuple

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)

# Shape labels
SHAPE_CIRCULAR   = "circular"
SHAPE_TRIANGULAR = "triangular"
SHAPE_ELONGATED  = "elongated"
SHAPE_RECTANGULAR = "rectangular"
SHAPE_UNKNOWN    = "unknown"

# Which shapes count as "unusual" for airborne objects
UNUSUAL_SHAPES = {SHAPE_CIRCULAR, SHAPE_TRIANGULAR, SHAPE_ELONGATED}


def _circularity(contour) -> float:
    """Circularity = 4π·Area / Perimeter² ∈ [0, 1], 1 = perfect circle."""
    area = cv2.contourArea(contour)
    perim = cv2.arcLength(contour, True)
    if perim < 1:
        return 0.0
    return (4 * math.pi * area) / (perim ** 2)


def analyse_shape(crop: np.ndarray) -> Tuple[str, float]:
    """
    Given a BGR image crop of a detected object, return:
        (shape_label: str, anomaly_score: float ∈ [0, 1])

    A score of 1.0 means the shape is highly unusual.
    """
    if crop is None or crop.size == 0:
        return SHAPE_UNKNOWN, 0.5

    # ── Pre-processing ────────────────────────────────────────────────
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive threshold handles varied lighting better than Canny alone
    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return SHAPE_UNKNOWN, 0.5

    # Work with the largest contour
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 10:
        return SHAPE_UNKNOWN, 0.3

    # ── Aspect ratio ──────────────────────────────────────────────────
    h, w = crop.shape[:2]
    aspect = max(w, h) / max(min(w, h), 1)

    # ── Polygon approximation ─────────────────────────────────────────
    epsilon = 0.04 * cv2.arcLength(c, True)
    approx  = cv2.approxPolyDP(c, epsilon, True)
    vertices = len(approx)

    # ── Circularity ───────────────────────────────────────────────────
    circ = _circularity(c)

    # ── Classify ─────────────────────────────────────────────────────
    if circ >= config.CIRCULAR_THRESHOLD:
        shape = SHAPE_CIRCULAR
        score = 0.9     # Circular airborne objects are very unusual

    elif aspect >= config.ELONGATED_ASPECT:
        shape = SHAPE_ELONGATED
        score = 0.8     # Cigar/rod shapes are unusual

    elif config.TRIANGLE_VERTEX_RANGE[0] <= vertices <= config.TRIANGLE_VERTEX_RANGE[1]:
        shape = SHAPE_TRIANGULAR
        score = 0.85

    elif 4 <= vertices <= 6:
        shape = SHAPE_RECTANGULAR
        score = 0.1     # Rectangles are normal (planes, birds in flight)

    else:
        shape = SHAPE_UNKNOWN
        score = 0.4

    logger.debug(
        f"Shape analysis: {shape} | circ={circ:.2f} aspect={aspect:.2f} "
        f"verts={vertices} score={score:.2f}"
    )
    return shape, score
