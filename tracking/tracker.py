"""
tracking/tracker.py

Centroid-based multi-object tracker.
Assigns persistent IDs across frames and maintains trajectory history.
"""

import logging
import math
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

import config
from detection.detector import Detection

logger = logging.getLogger(__name__)


@dataclass
class TrackedObject:
    """Represents a single object being tracked over time."""
    track_id: int
    class_name: str
    is_known_class: bool

    # Rolling history of (cx, cy, timestamp) tuples
    position_history: deque = field(
        default_factory=lambda: deque(maxlen=config.TRAJECTORY_HISTORY)
    )
    # Rolling history of (vx, vy) pixel-per-frame velocity vectors
    velocity_history: deque = field(
        default_factory=lambda: deque(maxlen=config.TRAJECTORY_HISTORY)
    )

    disappeared: int = 0          # Frames since last matched detection
    last_bbox: Optional[tuple] = None
    last_confidence: float = 0.0

    def update(self, det: Detection, timestamp: float):
        """Ingest a new detection match."""
        cx, cy = det.cx, det.cy

        # Compute velocity from previous position
        if self.position_history:
            prev_cx, prev_cy, _ = self.position_history[-1]
            vx = cx - prev_cx
            vy = cy - prev_cy
            self.velocity_history.append((vx, vy))

        self.position_history.append((cx, cy, timestamp))
        self.last_bbox = det.bbox
        self.last_confidence = det.confidence
        self.disappeared = 0

    @property
    def latest_position(self) -> Optional[Tuple[float, float]]:
        if self.position_history:
            cx, cy, _ = self.position_history[-1]
            return cx, cy
        return None

    @property
    def latest_velocity(self) -> Optional[Tuple[float, float]]:
        if self.velocity_history:
            return self.velocity_history[-1]
        return None

    @property
    def speed(self) -> float:
        """Current speed in px/frame."""
        v = self.latest_velocity
        if v:
            return math.hypot(v[0], v[1])
        return 0.0


class CentroidTracker:
    """
    Simple centroid-based tracker.

    Matches new detections to existing tracks using Euclidean distance.
    Falls back gracefully when scipy is unavailable.
    """

    def __init__(self):
        self.next_id = 0
        self.objects: Dict[int, TrackedObject] = OrderedDict()

    def update(
        self,
        detections: List[Detection],
        timestamp: float,
    ) -> Dict[int, TrackedObject]:
        """
        Update tracker with detections from the current frame.

        Returns the current dict of active TrackedObjects (keyed by ID).
        """
        # ── Case: no detections ────────────────────────────────────────────
        if not detections:
            for obj in self.objects.values():
                obj.disappeared += 1
            self._prune_disappeared()
            return self.objects

        # ── Case: no existing tracks – register all ────────────────────────
        if not self.objects:
            for det in detections:
                self._register(det, timestamp)
            return self.objects

        # ── Match detections to existing tracks ────────────────────────────
        existing_ids    = list(self.objects.keys())
        existing_cents  = np.array(
            [self.objects[tid].latest_position for tid in existing_ids],
            dtype=float,
        )
        new_cents = np.array(
            [(d.cx, d.cy) for d in detections], dtype=float
        )

        # Pairwise Euclidean distance matrix (existing × new)
        D = np.linalg.norm(
            existing_cents[:, np.newaxis] - new_cents[np.newaxis, :], axis=2
        )

        # Greedy matching: sort by distance, match each pair once
        rows = D.min(axis=1).argsort()          # existing sorted by closest match
        cols = D.argmin(axis=1)[rows]            # best new-det index per existing

        used_rows: set = set()
        used_cols: set = set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if D[row, col] > config.TRACKER_MAX_DISTANCE:
                continue    # Too far – not the same object
            track_id = existing_ids[row]
            self.objects[track_id].update(detections[col], timestamp)
            used_rows.add(row)
            used_cols.add(col)

        # Mark unmatched existing tracks as disappeared
        for row, track_id in enumerate(existing_ids):
            if row not in used_rows:
                self.objects[track_id].disappeared += 1

        # Register new detections that were not matched
        for col, det in enumerate(detections):
            if col not in used_cols:
                self._register(det, timestamp)

        self._prune_disappeared()
        return self.objects

    # ──────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────

    def _register(self, det: Detection, timestamp: float):
        obj = TrackedObject(
            track_id=self.next_id,
            class_name=det.class_name,
            is_known_class=det.is_known_class,
        )
        obj.update(det, timestamp)
        self.objects[self.next_id] = obj
        logger.debug(f"New track ID={self.next_id} class={det.class_name}")
        self.next_id += 1

    def _prune_disappeared(self):
        to_delete = [
            tid for tid, obj in self.objects.items()
            if obj.disappeared > config.TRACKER_MAX_DISAPPEARED
        ]
        for tid in to_delete:
            logger.debug(f"Dropping track ID={tid}")
            del self.objects[tid]
