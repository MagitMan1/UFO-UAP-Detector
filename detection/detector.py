"""
detection/detector.py

YOLOv8-based object detection.
Returns structured Detection objects per frame.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

import config

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """A single detected object in one frame."""
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    class_name: str
    confidence: float
    is_known_class: bool = True     # False if not in TRACKED_CLASSES

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def bbox(self) -> tuple:
        return (int(self.x1), int(self.y1), int(self.x2), int(self.y2))

    def crop(self, frame: np.ndarray) -> np.ndarray:
        """Return the cropped region of the frame corresponding to this detection."""
        h, w = frame.shape[:2]
        x1 = max(0, int(self.x1))
        y1 = max(0, int(self.y1))
        x2 = min(w, int(self.x2))
        y2 = min(h, int(self.y2))
        return frame[y1:y2, x1:x2]


class Detector:
    """
    Wraps YOLOv8 for object detection.

    Lazy-loads the model on first use so the process can be forked
    before the GPU context is initialised.
    """

    def __init__(self):
        self._model = None

    def _load_model(self):
        """Load the YOLO model (called once on first detect() call)."""
        try:
            from ultralytics import YOLO
            self._model = YOLO(config.YOLO_MODEL)
            logger.info(f"YOLO model loaded: {config.YOLO_MODEL} on {config.YOLO_DEVICE}")
        except ImportError:
            logger.error("ultralytics not installed. Run: pip install ultralytics")
            raise
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run inference on a single frame.

        Parameters
        ----------
        frame : np.ndarray   BGR image from OpenCV

        Returns
        -------
        List[Detection]  – may be empty
        """
        if self._model is None:
            self._load_model()

        detections: List[Detection] = []

        try:
            results = self._model.predict(
                frame,
                conf=config.YOLO_CONFIDENCE,
                device=config.YOLO_DEVICE,
                imgsz=config.YOLO_IMGSZ,
                verbose=False,
            )

            for result in results:
                if result.boxes is None:
                    continue

                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    class_id   = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())
                    class_name = result.names.get(class_id, "unknown")

                    # Determine if this is one of our monitored aerial classes
                    is_known = class_id in config.TRACKED_CLASSES

                    # Accept: known aerial classes OR anything with conf > threshold
                    # that is NOT a person/car/ground object
                    GROUND_CLASSES = {0, 1, 2, 3, 5, 6, 7}   # person, bicycle, car…
                    if class_id in GROUND_CLASSES:
                        continue    # Skip ground-level objects entirely

                    det = Detection(
                        x1=x1, y1=y1, x2=x2, y2=y2,
                        class_id=class_id,
                        class_name=class_name,
                        confidence=confidence,
                        is_known_class=is_known,
                    )
                    detections.append(det)

        except Exception as e:
            logger.error(f"Detection error: {e}", exc_info=True)

        return detections
