import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from models.pose_extractor import PoseFeatures
from models.temporal_classifier import LABEL_FALL, LABEL_INACTIVITY, LABEL_NEAR_FALL, LABEL_NORMAL, LABEL_NAMES

logger = logging.getLogger(__name__)


@dataclass
class DecisionResult:
    """Output of the fall decision engine for a single frame."""

    event: str = "normal"
    confidence: float = 0.0
    timestamp: float = field(default_factory=time.time)
    yolo_conf: float = 0.0
    pose_features: Optional[PoseFeatures] = None
    optical_flow_magnitude: float = 0.0
    temporal_class: int = LABEL_NORMAL
    temporal_confidence: float = 0.0
    triggered_rules: list = field(default_factory=list)


class FallDecisionEngine:
    """Multi-signal fall decision engine.

    Fuses three sources of evidence:
    1. YOLO-detected 'fall' class confidence
    2. MediaPipe pose biomechanical thresholds
    3. Temporal Random Forest classifier over sliding pose window
    4. Optical flow motion magnitude

    A fall is confirmed only when evidence from at least two sources agrees
    across at least `consecutive_frames_required` consecutive frames.
    """

    def __init__(
        self,
        yolo_conf_threshold: float = 0.7,
        body_aspect_ratio_threshold: float = 2.0,
        center_of_mass_threshold: float = 0.4,
        torso_vertical_angle_threshold: float = 30.0,
        knee_hip_angle_threshold: float = 120.0,
        consecutive_frames_required: int = 3,
        inactivity_seconds: float = 5.0,
        optical_flow_threshold: float = 2.0,
    ):
        self._yolo_conf_threshold = yolo_conf_threshold
        self._aspect_threshold = body_aspect_ratio_threshold
        self._com_threshold = center_of_mass_threshold
        self._torso_threshold = torso_vertical_angle_threshold
        self._knee_threshold = knee_hip_angle_threshold
        self._consec_required = consecutive_frames_required
        self._inactivity_seconds = inactivity_seconds
        self._flow_threshold = optical_flow_threshold

        self._consecutive_fall_count = 0
        self._last_motion_time = time.time()
        self._last_event = "normal"

    def decide(
        self,
        yolo_detections: list[dict],
        pose_features: PoseFeatures,
        optical_flow_magnitude: float,
        temporal_class: int,
        temporal_confidence: float,
    ) -> DecisionResult:
        """Evaluate all signals and return a DecisionResult for the current frame."""
        result = DecisionResult(
            pose_features=pose_features,
            optical_flow_magnitude=optical_flow_magnitude,
            temporal_class=temporal_class,
            temporal_confidence=temporal_confidence,
        )

        yolo_fall_conf = max(
            (d["conf"] for d in yolo_detections if d["class_id"] == 1), default=0.0
        )
        result.yolo_conf = yolo_fall_conf

        triggered_rules = []

        if yolo_fall_conf >= self._yolo_conf_threshold:
            triggered_rules.append("yolo_fall_class")

        if pose_features.landmarks_visible:
            if pose_features.body_aspect_ratio < (1.0 / self._aspect_threshold):
                triggered_rules.append("low_aspect_ratio")

            if pose_features.torso_vertical_angle < self._torso_threshold:
                triggered_rules.append("torso_near_horizontal")

            if pose_features.normalized_center_of_mass_y > (1.0 - self._com_threshold):
                triggered_rules.append("low_center_of_mass")

            if pose_features.knee_hip_angle < self._knee_threshold:
                triggered_rules.append("acute_knee_hip_angle")

        if temporal_class == LABEL_FALL and temporal_confidence > 0.6:
            triggered_rules.append("temporal_classifier_fall")

        if temporal_class == LABEL_NEAR_FALL and temporal_confidence > 0.6:
            triggered_rules.append("temporal_classifier_near_fall")

        result.triggered_rules = triggered_rules

        # Update inactivity timer
        if optical_flow_magnitude > self._flow_threshold:
            self._last_motion_time = time.time()

        inactivity_duration = time.time() - self._last_motion_time
        if inactivity_duration > self._inactivity_seconds:
            triggered_rules.append("prolonged_inactivity")

        # Require multi-source confirmation
        fall_signal_count = sum(
            1
            for rule in triggered_rules
            if rule in (
                "yolo_fall_class",
                "torso_near_horizontal",
                "low_aspect_ratio",
                "temporal_classifier_fall",
            )
        )

        if fall_signal_count >= 2:
            self._consecutive_fall_count += 1
        else:
            self._consecutive_fall_count = max(0, self._consecutive_fall_count - 1)

        if self._consecutive_fall_count >= self._consec_required:
            result.event = "fall"
            result.confidence = min(1.0, fall_signal_count / 4.0)
        elif "temporal_classifier_near_fall" in triggered_rules:
            result.event = "near_fall"
            result.confidence = temporal_confidence
        elif "prolonged_inactivity" in triggered_rules:
            result.event = "inactivity"
            result.confidence = min(1.0, inactivity_duration / (self._inactivity_seconds * 2))
        else:
            result.event = "normal"
            result.confidence = 1.0 - (fall_signal_count / 4.0)

        self._last_event = result.event
        return result

    def reset(self) -> None:
        self._consecutive_fall_count = 0
        self._last_motion_time = time.time()
        self._last_event = "normal"
