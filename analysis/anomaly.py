"""
analysis/anomaly.py

Combines motion metrics, shape analysis, and class information into a
single normalised anomaly score ∈ [0, 1].

Score ≥ config.ANOMALY_THRESHOLD → event is flagged for recording.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

import config
from tracking.tracker import TrackedObject
from detection.detector import Detection
from analysis.motion import compute_motion_metrics
from analysis.shape import analyse_shape

logger = logging.getLogger(__name__)


@dataclass
class AnomalyResult:
    """Full anomaly assessment for a tracked object in one frame."""
    track_id: int
    score: float                    # Final normalised score ∈ [0, 1]
    is_anomalous: bool
    shape_label: str
    shape_score: float
    motion_metrics: dict
    unknown_class_penalty: float
    breakdown: dict                 # Per-component contributions


def score_object(
    obj: TrackedObject,
    det: Optional[Detection],
    frame=None,
) -> AnomalyResult:
    """
    Compute the anomaly score for a tracked object.

    Parameters
    ----------
    obj   : TrackedObject  – tracked state (history, velocity, etc.)
    det   : Detection      – the current-frame detection (may be None)
    frame : np.ndarray     – the current frame (used for shape analysis)
    """
    weights = config.ANOMALY_WEIGHTS

    # ── 1. Unknown class ──────────────────────────────────────────────
    unknown_penalty = (
        weights.get("unknown_class", 0.4)
        if (det is not None and not det.is_known_class)
        else 0.0
    )

    # ── 2. Motion metrics ─────────────────────────────────────────────
    motion = compute_motion_metrics(obj)
    speed_contrib  = motion["speed"]        * weights.get("high_speed", 0.2)
    accel_contrib  = motion["acceleration"] * weights.get("sudden_acceleration", 0.2)
    erratic_contrib = max(
        motion["direction"], motion["smoothness"]
    ) * weights.get("erratic_trajectory", 0.2)

    # ── 3. Shape analysis ─────────────────────────────────────────────
    shape_label = "unknown"
    shape_score_raw = 0.0
    if det is not None and frame is not None:
        crop = det.crop(frame)
        shape_label, shape_score_raw = analyse_shape(crop)
    shape_contrib = shape_score_raw * weights.get("unusual_shape", 0.2)

    # ── 4. Aggregate ──────────────────────────────────────────────────
    raw_score = (
        unknown_penalty
        + speed_contrib
        + accel_contrib
        + erratic_contrib
        + shape_contrib
    )

    # Normalise: maximum possible raw score is the sum of all weights
    max_possible = sum(weights.values())
    final_score = min(raw_score / max(max_possible, 1e-9), 1.0)

    is_anomalous = final_score >= config.ANOMALY_THRESHOLD

    if is_anomalous:
        logger.info(
            f"[ANOMALY] track_id={obj.track_id} "
            f"class={obj.class_name} score={final_score:.3f} "
            f"shape={shape_label}"
        )

    breakdown = {
        "unknown_class":       unknown_penalty,
        "high_speed":          speed_contrib,
        "sudden_acceleration": accel_contrib,
        "erratic_trajectory":  erratic_contrib,
        "unusual_shape":       shape_contrib,
    }

    return AnomalyResult(
        track_id=obj.track_id,
        score=final_score,
        is_anomalous=is_anomalous,
        shape_label=shape_label,
        shape_score=shape_score_raw,
        motion_metrics=motion,
        unknown_class_penalty=unknown_penalty,
        breakdown=breakdown,
    )
