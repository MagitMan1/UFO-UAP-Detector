"""
config.py - Central configuration for the UAP/Anomaly Detection System
"""

import os

# ──────────────────────────────────────────────
# STREAM CONFIGURATION
# ──────────────────────────────────────────────
STREAMS = [
    # Example public webcam streams (replace with your targets)
    "https://www.youtube.com/watch?v=1EiC9bvVGnk",   # ISS Live Feed
    # "https://www.youtube.com/watch?v=ANOTHER_ID",
]

STREAM_RECONNECT_DELAY = 5       # Seconds before reconnect attempt
STREAM_MAX_RETRIES = 10          # Max retries before giving up on a stream
FRAME_SKIP = 2                   # Process every Nth frame (1 = every frame)
STREAM_TIMEOUT = 30              # Seconds before stream considered dead

# ──────────────────────────────────────────────
# DETECTION CONFIGURATION
# ──────────────────────────────────────────────
YOLO_MODEL = "yolov8n.pt"        # nano=fastest; s/m/l/x = larger/slower/better
YOLO_CONFIDENCE = 0.25           # Minimum detection confidence
YOLO_DEVICE = "cpu"              # "cpu" or "cuda" or "mps"
YOLO_IMGSZ = 640                 # Inference image size

# COCO classes to track (indices in YOLO COCO dataset)
TRACKED_CLASSES = {
    4:   "airplane",
    14:  "bird",
    # Note: drone/helicopter not in base COCO; added via custom logic
}
UNKNOWN_CLASS_PENALTY = 0.4      # Anomaly score boost for unrecognised objects

# ──────────────────────────────────────────────
# TRACKING CONFIGURATION
# ──────────────────────────────────────────────
TRACKER_MAX_DISAPPEARED = 30     # Frames before track is dropped
TRACKER_MAX_DISTANCE = 150       # Max pixel distance to match detections
TRAJECTORY_HISTORY = 60          # Number of past positions to remember

# ──────────────────────────────────────────────
# MOTION ANALYSIS
# ──────────────────────────────────────────────
SPEED_THRESHOLD = 30             # px/frame – above this is "fast"
ACCEL_THRESHOLD = 15             # px/frame² – above this is "sudden"
DIRECTION_CHANGE_THRESHOLD = 60  # Degrees – abrupt turn threshold
SMOOTHNESS_WINDOW = 10           # Frames for trajectory smoothness calc

# ──────────────────────────────────────────────
# SHAPE ANALYSIS
# ──────────────────────────────────────────────
CIRCULAR_THRESHOLD = 0.75        # Circularity ratio (1.0 = perfect circle)
ELONGATED_ASPECT = 3.0           # Aspect ratio above this = elongated/cigar
TRIANGLE_VERTEX_RANGE = (3, 5)   # Polygon vertices for triangle detection

# ──────────────────────────────────────────────
# ANOMALY SCORING WEIGHTS
# ──────────────────────────────────────────────
ANOMALY_WEIGHTS = {
    "unknown_class":        0.4,
    "high_speed":           0.2,
    "sudden_acceleration":  0.2,
    "erratic_trajectory":   0.2,
    "unusual_shape":        0.2,
}
ANOMALY_THRESHOLD = 0.6          # Score >= this triggers an event save

# ──────────────────────────────────────────────
# EVENT RECORDING
# ──────────────────────────────────────────────
FRAME_BUFFER_SIZE = 300          # Frames held in rolling buffer (~10s @ 30fps)
CLIP_PRE_SECONDS = 5             # Seconds of footage before the trigger
CLIP_POST_SECONDS = 5            # Seconds of footage after the trigger
TARGET_FPS = 30                  # Assumed stream FPS for clip timing

DETECTIONS_DIR = os.path.join(os.path.dirname(__file__), "detections")
IMAGES_DIR    = os.path.join(DETECTIONS_DIR, "images")
CLIPS_DIR     = os.path.join(DETECTIONS_DIR, "clips")
METADATA_FILE = os.path.join(DETECTIONS_DIR, "metadata.json")

# ──────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────
LOG_LEVEL = "INFO"               # DEBUG / INFO / WARNING / ERROR
LOG_FILE  = "uap_detector.log"
LOG_MAX_BYTES  = 10 * 1024 * 1024   # 10 MB per log file
LOG_BACKUP_COUNT = 5

# ──────────────────────────────────────────────
# DATABASE (optional – set USE_DB=True to enable)
# ──────────────────────────────────────────────
USE_DB   = True
DB_PATH  = os.path.join(DETECTIONS_DIR, "events.db")
