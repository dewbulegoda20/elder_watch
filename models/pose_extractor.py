import logging
import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "assets" / "pose_landmarker_lite.task"


@dataclass
class PoseFeatures:
    """Feature vector derived from a single-frame MediaPipe pose estimate."""

    body_aspect_ratio: float = 0.0
    normalized_center_of_mass_y: float = 0.5
    torso_vertical_angle: float = 90.0
    knee_hip_angle: float = 180.0
    head_to_ankle_ratio: float = 1.0
    velocity_magnitude: float = 0.0
    landmarks_visible: bool = False
    raw_landmarks: list = field(default_factory=list)

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.body_aspect_ratio,
                self.normalized_center_of_mass_y,
                self.torso_vertical_angle,
                self.knee_hip_angle,
                self.head_to_ankle_ratio,
                self.velocity_magnitude,
                float(self.landmarks_visible),
            ],
            dtype=np.float32,
        )


def download_model(dest: Path) -> bool:
    """Download the MediaPipe pose landmarker model file if not present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        logger.info("Downloading MediaPipe pose landmarker model...")
        urllib.request.urlretrieve(MODEL_URL, str(dest))
        if dest.stat().st_size > 1024:
            logger.info("Model downloaded: %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
            return True
    except Exception as exc:
        logger.warning("Could not download pose model: %s", exc)
    return False


class PoseFeatureExtractor:
    """Extracts biomechanical fall-indicator features from video frames.

    Uses MediaPipe PoseLandmarker (tasks API, v0.10+) when the model file is
    available. Falls back to a background-subtraction heuristic that still
    provides body_aspect_ratio and velocity estimates when MediaPipe is
    unavailable (e.g., in CI environments without network access).
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 1,
        model_path: Optional[str] = None,
    ):
        self._min_det_conf = min_detection_confidence
        self._min_track_conf = min_tracking_confidence
        self._landmarker = None
        self._prev_landmarks: Optional[np.ndarray] = None
        self._prev_gray: Optional[np.ndarray] = None

        resolved_model = Path(model_path) if model_path else DEFAULT_MODEL_PATH

        if not resolved_model.exists() or resolved_model.stat().st_size < 1024:
            download_model(resolved_model)

        if resolved_model.exists() and resolved_model.stat().st_size > 1024:
            self._init_landmarker(resolved_model)
        else:
            logger.warning(
                "MediaPipe model not available at %s. "
                "Falling back to heuristic-only pose estimation. "
                "Place pose_landmarker_lite.task in assets/ for full functionality.",
                resolved_model,
            )

    def _init_landmarker(self, model_path: Path) -> None:
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions

            base_options = BaseOptions(model_asset_path=str(model_path))
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                min_pose_detection_confidence=self._min_det_conf,
                min_tracking_confidence=self._min_track_conf,
                num_poses=1,
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(options)
            logger.info("MediaPipe PoseLandmarker initialized")
        except Exception as exc:
            logger.warning("MediaPipe init failed: %s — using heuristic fallback", exc)
            self._landmarker = None

    def extract(self, frame: np.ndarray, bbox: Optional[tuple] = None) -> PoseFeatures:
        """Extract pose features from a frame, optionally cropped to a bounding box."""
        if bbox is not None:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            h, w = frame.shape[:2]
            crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        else:
            crop = frame

        if crop.size == 0:
            return PoseFeatures()

        if self._landmarker is not None:
            return self._extract_mediapipe(crop)
        return self._extract_heuristic(crop)

    def _extract_mediapipe(self, crop: np.ndarray) -> PoseFeatures:
        import mediapipe as mp

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            self._prev_landmarks = None
            return PoseFeatures()

        landmarks = result.pose_landmarks[0]
        pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
        features = self._compute_features(pts)
        features.raw_landmarks = pts.tolist()
        features.landmarks_visible = True
        return features

    def _extract_heuristic(self, crop: np.ndarray) -> PoseFeatures:
        """Estimate basic pose features from foreground motion without landmark model."""
        features = PoseFeatures()
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray_small = cv2.resize(gray, (64, 64))

        if self._prev_gray is not None:
            diff = cv2.absdiff(gray_small, self._prev_gray)
            _, mask = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
            coords = cv2.findNonZero(mask)
            if coords is not None and len(coords) > 10:
                pts = coords.reshape(-1, 2).astype(np.float32) / 64.0
                y_span = pts[:, 1].max() - pts[:, 1].min() + 1e-6
                x_span = pts[:, 0].max() - pts[:, 0].min() + 1e-6
                features.body_aspect_ratio = float(y_span / x_span)
                features.normalized_center_of_mass_y = float(pts[:, 1].mean())

                if self._prev_landmarks is not None:
                    prev_mean = self._prev_landmarks
                    curr_mean = pts.mean(axis=0)
                    features.velocity_magnitude = float(np.linalg.norm(curr_mean - prev_mean))
                    self._prev_landmarks = curr_mean
                else:
                    self._prev_landmarks = pts.mean(axis=0)

                features.landmarks_visible = True

        self._prev_gray = gray_small
        return features

    def _compute_features(self, pts: np.ndarray) -> PoseFeatures:
        features = PoseFeatures()

        nose = pts[NOSE, :2]
        l_shoulder = pts[LEFT_SHOULDER, :2]
        r_shoulder = pts[RIGHT_SHOULDER, :2]
        l_hip = pts[LEFT_HIP, :2]
        r_hip = pts[RIGHT_HIP, :2]
        l_knee = pts[LEFT_KNEE, :2]
        r_knee = pts[RIGHT_KNEE, :2]
        l_ankle = pts[LEFT_ANKLE, :2]
        r_ankle = pts[RIGHT_ANKLE, :2]

        shoulder_mid = (l_shoulder + r_shoulder) / 2
        hip_mid = (l_hip + r_hip) / 2
        ankle_mid = (l_ankle + r_ankle) / 2

        body_height = pts[:, 1].max() - pts[:, 1].min() + 1e-6
        body_width = pts[:, 0].max() - pts[:, 0].min() + 1e-6
        features.body_aspect_ratio = float(body_height / body_width)

        features.normalized_center_of_mass_y = float(hip_mid[1])

        torso_vec = shoulder_mid - hip_mid
        vertical = np.array([0.0, -1.0])
        cos_angle = np.dot(torso_vec, vertical) / (np.linalg.norm(torso_vec) + 1e-6)
        features.torso_vertical_angle = float(np.degrees(np.arccos(np.clip(cos_angle, -1, 1))))

        features.knee_hip_angle = float(
            (self._joint_angle(l_hip, l_knee, l_ankle) + self._joint_angle(r_hip, r_knee, r_ankle))
            / 2
        )

        features.head_to_ankle_ratio = float(nose[1]) / (float(ankle_mid[1]) + 1e-6)

        current_center = hip_mid.copy()
        if self._prev_landmarks is not None:
            features.velocity_magnitude = float(np.linalg.norm(current_center - self._prev_landmarks))
        self._prev_landmarks = current_center

        return features

    @staticmethod
    def _joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        ba = a - b
        bc = c - b
        cos_val = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return float(np.degrees(np.arccos(np.clip(cos_val, -1, 1))))

    def reset(self) -> None:
        self._prev_landmarks = None
        self._prev_gray = None

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
