"""
main.py

Entry point for the UAP / Aerial Anomaly Detection System.

Spawns one processing thread per configured stream.
Each thread runs an infinite detect → track → score → save loop.
"""

import logging
import signal
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

# ── Bootstrap logging before any other local imports ──────────────────
from utils.logger import setup_logging
setup_logging()

import config
from streams.stream_manager import StreamManager, StreamReader
from detection.detector import Detector
from tracking.tracker import CentroidTracker
from analysis.anomaly import score_object
from storage.saver import EventSaver

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────
# Graceful shutdown flag
# ─────────────────────────────────────────────────────────────────────
_shutdown = threading.Event()

def _handle_signal(sig, frame):
    logger.info(f"Signal {sig} received – initiating shutdown…")
    _shutdown.set()

signal.signal(signal.SIGINT,  _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


# ─────────────────────────────────────────────────────────────────────
# Per-stream processing loop
# ─────────────────────────────────────────────────────────────────────

def process_stream(reader: StreamReader, saver: EventSaver):
    """
    Main loop for a single stream.
    Runs until _shutdown is set or the stream dies beyond recovery.
    """
    stream_url = reader.youtube_url
    logger.info(f"Processing loop started for: {stream_url}")

    detector = Detector()
    tracker  = CentroidTracker()

    # Track which object IDs have already triggered a save in the last N frames
    # to avoid flooding disk with duplicate events for the same object.
    recently_saved: dict[int, float] = {}    # track_id → timestamp of last save
    SAVE_COOLDOWN = 30.0                     # Seconds between saves per track

    frame_count  = 0
    last_ts      = time.time()

    while not _shutdown.is_set():
        entry = reader.read_frame()
        if entry is None:
            time.sleep(0.05)
            continue

        timestamp, frame = entry
        frame_count += 1

        # ── Frame skip ────────────────────────────────────────────────
        if frame_count % config.FRAME_SKIP != 0:
            continue

        # ── Detection ─────────────────────────────────────────────────
        try:
            detections = detector.detect(frame)
        except Exception as e:
            logger.error(f"Detection failed: {e}", exc_info=True)
            continue

        # ── Tracking ──────────────────────────────────────────────────
        active_tracks = tracker.update(detections, timestamp)

        # ── Build det lookup (centroid → Detection) ───────────────────
        det_by_centroid = {(d.cx, d.cy): d for d in detections}

        # ── Score each track ──────────────────────────────────────────
        for track_id, obj in active_tracks.items():
            if obj.disappeared > 0:
                continue    # Only score objects with a current detection

            # Find the matching Detection for this track (by proximity)
            matched_det = _find_matching_det(obj, detections)

            result = score_object(obj, matched_det, frame)

            # ── Draw live overlay (optional) ───────────────────────────
            # Uncomment to display a live window (not suitable for headless)
            # _draw_live(frame, obj, matched_det, result)

            # ── Save anomalous events ──────────────────────────────────
            if result.is_anomalous:
                now = time.time()
                last_save = recently_saved.get(track_id, 0)

                if now - last_save > SAVE_COOLDOWN:
                    buffer_snapshot = reader.get_buffer_snapshot()
                    saver.save_event(
                        frame=frame,
                        frame_buffer=buffer_snapshot,
                        det=matched_det,
                        obj=obj,
                        result=result,
                        stream_url=stream_url,
                    )
                    recently_saved[track_id] = now

        # ── Periodic heartbeat log ────────────────────────────────────
        now = time.time()
        if now - last_ts >= 60:
            fps_approx = frame_count / max(now - last_ts, 1)
            logger.info(
                f"[{stream_url[-30:]}] "
                f"frames={frame_count} active_tracks={len(active_tracks)} "
                f"≈{fps_approx:.1f}fps"
            )
            last_ts      = now
            frame_count  = 0
            # Clean up old cooldown entries
            recently_saved = {
                k: v for k, v in recently_saved.items()
                if now - v < SAVE_COOLDOWN * 2
            }

    logger.info(f"Processing loop ended for: {stream_url}")


def _find_matching_det(obj, detections):
    """Return the Detection whose centroid is closest to obj's last position."""
    pos = obj.latest_position
    if pos is None or not detections:
        return None
    cx, cy = pos
    best, best_d = None, float("inf")
    for d in detections:
        dist = ((d.cx - cx) ** 2 + (d.cy - cy) ** 2) ** 0.5
        if dist < best_d:
            best_d = dist
            best   = d
    return best if best_d < config.TRACKER_MAX_DISTANCE else None


# ─────────────────────────────────────────────────────────────────────
# Live display helper (optional)
# ─────────────────────────────────────────────────────────────────────

def _draw_live(frame, obj, det, result):
    """Draw bounding box + score directly; show in OpenCV window."""
    from storage.saver import _draw_annotation
    annotated = _draw_annotation(frame.copy(), det, obj, result)
    cv2.imshow(f"Stream {obj.track_id}", annotated)
    cv2.waitKey(1)


# ─────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────

def main():
    logger.info("=" * 60)
    logger.info("UAP / Aerial Anomaly Detection System starting…")
    logger.info(f"Monitoring {len(config.STREAMS)} stream(s)")
    logger.info("=" * 60)

    saver  = EventSaver()
    sm     = StreamManager(config.STREAMS)
    sm.start_all()

    if not sm.get_active_readers():
        logger.error("No streams could be started. Exiting.")
        sys.exit(1)

    # Launch one processing thread per active stream
    threads: list[threading.Thread] = []
    for reader in sm.get_active_readers():
        t = threading.Thread(
            target=process_stream,
            args=(reader, saver),
            daemon=True,
            name=f"proc-{reader.youtube_url[-20:]}",
        )
        t.start()
        threads.append(t)

    # ── Main thread: health monitor ───────────────────────────────────
    try:
        while not _shutdown.is_set():
            time.sleep(30)
            sm.health_check()      # Restart any dead streams
    except KeyboardInterrupt:
        _shutdown.set()

    # ── Graceful shutdown ─────────────────────────────────────────────
    logger.info("Shutdown signal received. Stopping streams…")
    sm.stop_all()
    for t in threads:
        t.join(timeout=10)
    logger.info("All threads stopped. Goodbye.")


if __name__ == "__main__":
    main()
