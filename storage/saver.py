"""
storage/saver.py

Saves anomalous events:
  - Full-frame PNG snapshot
  - Cropped object PNG
  - 5–10s video clip (pre + post trigger) from the frame buffer
  - JSON metadata record
  - SQLite database entry (optional)
"""

import cv2
import json
import logging
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

import config
from analysis.anomaly import AnomalyResult
from tracking.tracker import TrackedObject
from detection.detector import Detection

logger = logging.getLogger(__name__)

# Thread lock for JSON/DB writes
_write_lock = threading.Lock()


def _ensure_dirs():
    Path(config.IMAGES_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.CLIPS_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.DETECTIONS_DIR).mkdir(parents=True, exist_ok=True)


# ────────────────────────────────────────────────────────────────────
# SQLite helpers
# ────────────────────────────────────────────────────────────────────

def _init_db():
    if not config.USE_DB:
        return
    with sqlite3.connect(config.DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   TEXT    NOT NULL,
                stream_url  TEXT,
                track_id    INTEGER,
                class_name  TEXT,
                anomaly_score REAL,
                shape_label TEXT,
                speed       REAL,
                acceleration REAL,
                image_path  TEXT,
                clip_path   TEXT,
                metadata_json TEXT
            )
            """
        )
        conn.commit()


def _insert_db(record: dict):
    if not config.USE_DB:
        return
    try:
        with sqlite3.connect(config.DB_PATH) as conn:
            conn.execute(
                """
                INSERT INTO events
                (timestamp, stream_url, track_id, class_name, anomaly_score,
                 shape_label, speed, acceleration, image_path, clip_path, metadata_json)
                VALUES (:timestamp, :stream_url, :track_id, :class_name,
                        :anomaly_score, :shape_label, :speed, :acceleration,
                        :image_path, :clip_path, :metadata_json)
                """,
                record,
            )
            conn.commit()
    except Exception as e:
        logger.error(f"DB insert error: {e}")


# ────────────────────────────────────────────────────────────────────
# Event saving
# ────────────────────────────────────────────────────────────────────

class EventSaver:
    """Handles all persistence for a detected anomaly event."""

    def __init__(self):
        _ensure_dirs()
        _init_db()

    def save_event(
        self,
        frame: np.ndarray,
        frame_buffer: List[Tuple[float, np.ndarray]],  # [(timestamp, frame), …]
        det: Optional[Detection],
        obj: TrackedObject,
        result: AnomalyResult,
        stream_url: str,
    ) -> dict:
        """
        Persist a full anomaly event.

        Returns the metadata dict that was saved.
        """
        ts = datetime.now(timezone.utc)
        ts_str = ts.strftime("%Y%m%d_%H%M%S_%f")
        stem = f"event_{ts_str}_track{obj.track_id}"

        # ── Image snapshot ────────────────────────────────────────────
        img_path = os.path.join(config.IMAGES_DIR, f"{stem}_full.jpg")
        annotated = _draw_annotation(frame.copy(), det, obj, result)
        cv2.imwrite(img_path, annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # ── Cropped object ────────────────────────────────────────────
        crop_path = ""
        if det is not None:
            crop = det.crop(frame)
            if crop.size > 0:
                crop_path = os.path.join(config.IMAGES_DIR, f"{stem}_crop.jpg")
                cv2.imwrite(crop_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # ── Video clip ────────────────────────────────────────────────
        clip_path = ""
        if frame_buffer:
            clip_path = os.path.join(config.CLIPS_DIR, f"{stem}.mp4")
            _save_clip(clip_path, frame_buffer, frame, config.TARGET_FPS)

        # ── Metadata record ───────────────────────────────────────────
        metadata = {
            "timestamp":     ts.isoformat(),
            "stream_url":    stream_url,
            "track_id":      obj.track_id,
            "class_name":    obj.class_name,
            "is_known_class": obj.is_known_class,
            "anomaly_score": round(result.score, 4),
            "shape_label":   result.shape_label,
            "speed":         round(result.motion_metrics.get("speed", 0), 4),
            "acceleration":  round(result.motion_metrics.get("acceleration", 0), 4),
            "direction_changes": round(result.motion_metrics.get("direction", 0), 4),
            "smoothness":    round(result.motion_metrics.get("smoothness", 0), 4),
            "score_breakdown": result.breakdown,
            "image_path":    img_path,
            "crop_path":     crop_path,
            "clip_path":     clip_path,
        }

        self._append_metadata(metadata)
        _insert_db({
            "timestamp":      metadata["timestamp"],
            "stream_url":     stream_url,
            "track_id":       obj.track_id,
            "class_name":     obj.class_name,
            "anomaly_score":  result.score,
            "shape_label":    result.shape_label,
            "speed":          metadata["speed"],
            "acceleration":   metadata["acceleration"],
            "image_path":     img_path,
            "clip_path":      clip_path,
            "metadata_json":  json.dumps(metadata),
        })

        logger.info(
            f"Event saved: score={result.score:.3f} "
            f"img={os.path.basename(img_path)} "
            f"clip={os.path.basename(clip_path) if clip_path else 'none'}"
        )
        return metadata

    # ──────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────

    def _append_metadata(self, record: dict):
        with _write_lock:
            existing = []
            if os.path.exists(config.METADATA_FILE):
                try:
                    with open(config.METADATA_FILE, "r") as f:
                        existing = json.load(f)
                except (json.JSONDecodeError, OSError):
                    existing = []
            existing.append(record)
            with open(config.METADATA_FILE, "w") as f:
                json.dump(existing, f, indent=2)


# ────────────────────────────────────────────────────────────────────
# Drawing helper
# ────────────────────────────────────────────────────────────────────

def _draw_annotation(
    frame: np.ndarray,
    det: Optional[Detection],
    obj: TrackedObject,
    result: AnomalyResult,
) -> np.ndarray:
    """Draw bounding box, ID, class, and score on the frame."""
    if det is None:
        return frame

    color = (0, 0, 255) if result.is_anomalous else (0, 255, 0)
    x1, y1, x2, y2 = det.bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = (
        f"ID:{obj.track_id} {obj.class_name} "
        f"score:{result.score:.2f} shape:{result.shape_label}"
    )
    cv2.putText(
        frame, label,
        (x1, max(y1 - 8, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5, color, 1, cv2.LINE_AA,
    )

    # Draw trajectory
    history = list(obj.position_history)
    for i in range(1, len(history)):
        pt1 = (int(history[i - 1][0]), int(history[i - 1][1]))
        pt2 = (int(history[i][0]),     int(history[i][1]))
        cv2.line(frame, pt1, pt2, (255, 165, 0), 1)

    return frame


# ────────────────────────────────────────────────────────────────────
# Clip saver
# ────────────────────────────────────────────────────────────────────

def _save_clip(
    path: str,
    buffer: List[Tuple[float, np.ndarray]],
    trigger_frame: np.ndarray,
    fps: int,
):
    """Write a video clip from the frame buffer."""
    if not buffer:
        return

    h, w = trigger_frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    try:
        writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
        for _, frame in buffer:
            if frame.shape[:2] != (h, w):
                frame = cv2.resize(frame, (w, h))
            writer.write(frame)
        writer.write(trigger_frame)   # Include the actual trigger frame
        writer.release()
    except Exception as e:
        logger.error(f"Clip write error: {e}")
