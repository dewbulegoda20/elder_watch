import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class YOLODetector:
    """Thin wrapper around Ultralytics YOLOv8 for person and fall detection.

    Handles model loading, inference, and bounding-box extraction.
    Falls back gracefully if no person is detected.
    """

    def __init__(
        self,
        weights_path: str,
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        image_size: int = 640,
        device: str = "cpu",
    ):
        from ultralytics import YOLO

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.image_size = image_size
        self.device = device

        self.model = YOLO(weights_path)
        logger.info("YOLODetector loaded: %s", weights_path)

    def detect(self, frame: np.ndarray) -> list[dict]:
        """Run inference on a single BGR frame.

        Returns a list of detection dicts, each with keys:
            bbox: (x1, y1, x2, y2) in pixel coordinates
            conf: float confidence score
            class_id: int (0=person, 1=fall)
            class_name: str
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )

        detections = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = result.names[class_id]
                detections.append(
                    {
                        "bbox": (x1, y1, x2, y2),
                        "conf": conf,
                        "class_id": class_id,
                        "class_name": class_name,
                    }
                )

        return detections

    def get_person_crops(
        self, frame: np.ndarray, min_conf: float = 0.7
    ) -> list[tuple[dict, np.ndarray]]:
        """Detect persons above min_conf and return (detection, cropped_frame) pairs."""
        detections = self.detect(frame)
        crops = []
        for det in detections:
            if det["class_id"] == 0 and det["conf"] >= min_conf:
                x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
                h, w = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    crops.append((det, crop))
        return crops
