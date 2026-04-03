# UAP / Aerial Anomaly Detection System

A 24/7 modular pipeline that monitors live YouTube webcam streams,
detects airborne objects, analyses their motion and shape, and records
anomalous events for later review.

---

## Architecture

```
uap_detector/
│
├── main.py               ← Entry point & orchestration
├── config.py             ← All tunable parameters
│
├── streams/
│   └── stream_manager.py ← yt-dlp extraction + OpenCV capture + reconnect
│
├── detection/
│   └── detector.py       ← YOLOv8 object detection
│
├── tracking/
│   └── tracker.py        ← Centroid-based multi-object tracking
│
├── analysis/
│   ├── motion.py         ← Speed, acceleration, direction, smoothness scores
│   ├── shape.py          ← Circularity, aspect ratio, polygon vertex count
│   └── anomaly.py        ← Weighted composite anomaly score
│
├── storage/
│   └── saver.py          ← Saves images, clips, JSON metadata, SQLite records
│
└── utils/
    └── logger.py         ← Rotating file + coloured console logging
```

---

## Requirements

- Python 3.10+
- `yt-dlp` installed and on PATH
- (Optional) NVIDIA GPU with CUDA for faster inference

---

## Installation

```bash
# 1. Clone / unzip the project
cd uap_detector

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. (Optional) GPU acceleration
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 5. YOLOv8 will auto-download yolov8n.pt on first run
#    or pre-download it:
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

---

## Configuration

Edit `config.py` to set:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `STREAMS` | ISS feed | List of YouTube URLs to monitor |
| `YOLO_MODEL` | `yolov8n.pt` | Model size (n/s/m/l/x) |
| `YOLO_DEVICE` | `cpu` | `cpu`, `cuda`, or `mps` |
| `ANOMALY_THRESHOLD` | `0.6` | Score that triggers a save |
| `FRAME_SKIP` | `2` | Process every Nth frame |
| `CLIP_PRE_SECONDS` | `5` | Buffer seconds before trigger |
| `USE_DB` | `True` | Enable SQLite logging |

---

## Running

```bash
# Single command
python main.py

# Background / 24-7 with systemd:
# Copy uap-detector.service to /etc/systemd/system/
# systemctl enable --now uap-detector
```

Press `Ctrl+C` for graceful shutdown.

---

## Output

All detections are saved under `detections/`:

```
detections/
├── images/
│   ├── event_20240315_143022_000000_track3_full.jpg   ← annotated frame
│   └── event_20240315_143022_000000_track3_crop.jpg   ← cropped object
├── clips/
│   └── event_20240315_143022_000000_track3.mp4        ← 5–10s clip
├── metadata.json                                       ← all events
└── events.db                                           ← SQLite database
```

### Metadata record example

```json
{
  "timestamp": "2024-03-15T14:30:22.123456+00:00",
  "stream_url": "https://www.youtube.com/watch?v=...",
  "track_id": 3,
  "class_name": "unknown",
  "is_known_class": false,
  "anomaly_score": 0.74,
  "shape_label": "circular",
  "speed": 0.82,
  "acceleration": 0.67,
  "direction_changes": 0.40,
  "smoothness": 0.55,
  "score_breakdown": {
    "unknown_class": 0.4,
    "high_speed": 0.164,
    "sudden_acceleration": 0.134,
    "erratic_trajectory": 0.11,
    "unusual_shape": 0.18
  },
  "image_path": "detections/images/event_..._full.jpg",
  "clip_path":  "detections/clips/event_....mp4"
}
```

---

## Anomaly Scoring

| Feature | Weight | Trigger condition |
|---------|--------|-------------------|
| Unknown object class | 0.4 | Object not in `TRACKED_CLASSES` |
| High speed | 0.2 | Speed > `SPEED_THRESHOLD` px/frame |
| Sudden acceleration | 0.2 | Δspeed > `ACCEL_THRESHOLD` px/frame² |
| Erratic trajectory | 0.2 | High direction changes or residuals |
| Unusual shape | 0.2 | Circular, triangular, or elongated |

Score is normalised to [0, 1]. Events with score ≥ `ANOMALY_THRESHOLD` (default 0.6) are recorded.

---

## Adding Streams

```python
# config.py
STREAMS = [
    "https://www.youtube.com/watch?v=STREAM_ID_1",
    "https://www.youtube.com/watch?v=STREAM_ID_2",
]
```

Each stream runs in its own thread.  All threads share the same `EventSaver` instance (thread-safe).

---

## Notes

- The system detects *anomalous aerial behaviour*, not UFOs specifically.
- YOLOv8 nano (`yolov8n.pt`) balances speed and accuracy for real-time use.
- For better accuracy use `yolov8s.pt` or larger; set `YOLO_DEVICE="cuda"` for GPU.
- Frame skip (`FRAME_SKIP=2`) halves CPU usage with minimal tracking impact.
