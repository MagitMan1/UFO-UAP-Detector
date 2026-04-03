"""
analysis/motion.py

Computes motion metrics from a TrackedObject's history:
  - speed
  - acceleration
  - direction changes
  - trajectory smoothness

Each function returns a float score in [0, 1] where 1 = maximally anomalous.
"""

import math
import logging
from typing import Optional

import numpy as np

import config
from tracking.tracker import TrackedObject

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────
# Helper: extract position array
# ────────────────────────────────────────────────────────────────────

def _positions(obj: TrackedObject) -> Optional[np.ndarray]:
    """Return Nx2 array of (cx, cy) positions, or None if too few points."""
    hist = list(obj.position_history)
    if len(hist) < 2:
        return None
    return np.array([[cx, cy] for cx, cy, _ in hist])


def _velocities(obj: TrackedObject) -> Optional[np.ndarray]:
    """Return (N-1)x2 array of velocity vectors."""
    vels = list(obj.velocity_history)
    if len(vels) < 1:
        return None
    return np.array(vels)


# ────────────────────────────────────────────────────────────────────
# Speed score
# ────────────────────────────────────────────────────────────────────

def speed_score(obj: TrackedObject) -> float:
    """
    Returns a 0–1 score based on current speed vs threshold.
    1.0 means speed is ≥ 3× the threshold.
    """
    s = obj.speed
    if s <= 0:
        return 0.0
    ratio = s / max(config.SPEED_THRESHOLD, 1)
    return min(ratio / 3.0, 1.0)     # Normalise: ratio of 3 → score of 1


# ────────────────────────────────────────────────────────────────────
# Acceleration score
# ────────────────────────────────────────────────────────────────────

def acceleration_score(obj: TrackedObject) -> float:
    """
    Measures the magnitude of change in speed between consecutive frames.
    Sudden spikes push score toward 1.
    """
    vels = _velocities(obj)
    if vels is None or len(vels) < 2:
        return 0.0

    speeds = np.linalg.norm(vels, axis=1)
    accel  = np.abs(np.diff(speeds))

    if len(accel) == 0:
        return 0.0

    max_accel = float(accel.max())
    ratio = max_accel / max(config.ACCEL_THRESHOLD, 1)
    return min(ratio / 3.0, 1.0)


# ────────────────────────────────────────────────────────────────────
# Direction change score
# ────────────────────────────────────────────────────────────────────

def direction_change_score(obj: TrackedObject) -> float:
    """
    Measures abrupt heading changes.
    Returns fraction of frame-to-frame angle changes that exceed the threshold.
    """
    vels = _velocities(obj)
    if vels is None or len(vels) < 2:
        return 0.0

    # Compute angle between consecutive velocity vectors
    angles = []
    for i in range(len(vels) - 1):
        v1, v2 = vels[i], vels[i + 1]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 0.5 or n2 < 0.5:
            continue    # Near-stationary – skip
        cos_theta = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        angle_deg = math.degrees(math.acos(cos_theta))
        angles.append(angle_deg)

    if not angles:
        return 0.0

    threshold = config.DIRECTION_CHANGE_THRESHOLD
    abrupt = sum(1 for a in angles if a > threshold)
    return min(abrupt / max(len(angles), 1), 1.0)


# ────────────────────────────────────────────────────────────────────
# Trajectory smoothness score
# ────────────────────────────────────────────────────────────────────

def smoothness_score(obj: TrackedObject) -> float:
    """
    Measures how erratic the trajectory is.
    Fits a straight line to the recent positions and measures residuals.
    High residuals (relative to total path length) → high score.
    """
    positions = _positions(obj)
    if positions is None or len(positions) < config.SMOOTHNESS_WINDOW:
        return 0.0

    recent = positions[-config.SMOOTHNESS_WINDOW:]

    # Total path length
    diffs = np.diff(recent, axis=0)
    path_len = float(np.linalg.norm(diffs, axis=1).sum())
    if path_len < 1:
        return 0.0

    # Fit line: y = mx + b via least squares
    x, y = recent[:, 0], recent[:, 1]
    try:
        coeffs = np.polyfit(x, y, 1)
        y_fit  = np.polyval(coeffs, x)
        residuals = np.abs(y - y_fit)
        mean_residual = float(residuals.mean())
    except (np.linalg.LinAlgError, ValueError):
        return 0.0

    # Normalise residuals relative to path length
    ratio = mean_residual / max(path_len, 1)
    return min(ratio * 5, 1.0)     # Scale so 20% deviation → score ≈ 1


# ────────────────────────────────────────────────────────────────────
# Composite motion metrics dict
# ────────────────────────────────────────────────────────────────────

def compute_motion_metrics(obj: TrackedObject) -> dict:
    """Return all motion scores as a dict."""
    return {
        "speed":          speed_score(obj),
        "acceleration":   acceleration_score(obj),
        "direction":      direction_change_score(obj),
        "smoothness":     smoothness_score(obj),
    }
