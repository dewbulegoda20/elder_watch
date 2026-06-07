import cv2
import numpy as np
from typing import Optional

from models.decision_engine import DecisionResult

EVENT_COLORS = {
    "normal": (0, 200, 0),
    "near_fall": (0, 165, 255),
    "fall": (0, 0, 255),
    "inactivity": (128, 0, 128),
}


def draw_detections(
    frame: np.ndarray,
    detections: list[dict],
    decision: Optional[DecisionResult] = None,
    show_landmarks: bool = True,
    landmarks: Optional[list] = None,
) -> np.ndarray:
    """Annotate a frame with YOLO bounding boxes, decision overlay, and pose landmarks.

    Returns the annotated frame without modifying the original.
    """
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        class_name = det.get("class_name", str(det.get("class_id", "")))
        conf = det["conf"]
        color = (0, 0, 255) if det.get("class_id", 0) == 1 else (0, 200, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            f"{class_name} {conf:.2f}",
            (x1, max(y1 - 8, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    if show_landmarks and landmarks:
        for lm in landmarks:
            if len(lm) >= 2:
                px, py = int(lm[0] * w), int(lm[1] * h)
                cv2.circle(annotated, (px, py), 3, (255, 200, 0), -1)

    if decision is not None:
        event = decision.event
        color = EVENT_COLORS.get(event, (255, 255, 255))
        label = f"{event.upper()}  conf={decision.confidence:.2f}"
        cv2.rectangle(annotated, (0, 0), (w, 40), (0, 0, 0), -1)
        cv2.putText(annotated, label, (10, 28), cv2.FONT_HERSHEY_DUPLEX, 0.85, color, 2)

        if decision.triggered_rules:
            rules_text = "  |  ".join(decision.triggered_rules)
            cv2.putText(
                annotated,
                rules_text,
                (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (200, 200, 200),
                1,
            )

    return annotated


def draw_optical_flow_overlay(
    frame: np.ndarray,
    flow_magnitude: float,
    threshold: float = 2.0,
) -> np.ndarray:
    """Draw a small motion indicator badge on the frame."""
    annotated = frame.copy()
    h, w = annotated.shape[:2]
    color = (0, 165, 255) if flow_magnitude > threshold else (100, 100, 100)
    cv2.circle(annotated, (w - 20, 20), 10, color, -1)
    cv2.putText(
        annotated,
        f"flow {flow_magnitude:.1f}",
        (w - 80, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        color,
        1,
    )
    return annotated
