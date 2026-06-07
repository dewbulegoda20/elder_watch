import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class OpticalFlowAnalyzer:
    """Computes dense optical flow between consecutive frames using Farneback's method.

    Provides a motion magnitude scalar used as a supplementary fall signal
    alongside YOLO detections and MediaPipe pose features.
    """

    def __init__(self, motion_magnitude_threshold: float = 2.0):
        self.threshold = motion_magnitude_threshold
        self._prev_gray: Optional[np.ndarray] = None

    def compute(self, frame: np.ndarray) -> tuple[float, np.ndarray]:
        """Compute mean optical flow magnitude for the current frame.

        Args:
            frame: BGR image array.

        Returns:
            Tuple of (mean_magnitude, flow_array).
            flow_array is zero-valued on the first call (no previous frame).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (160, 120))

        if self._prev_gray is None:
            self._prev_gray = gray
            return 0.0, np.zeros((*gray.shape, 2), dtype=np.float32)

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray,
            gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        self._prev_gray = gray

        magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mean_magnitude = float(np.mean(magnitude))
        return mean_magnitude, flow

    def is_high_motion(self, magnitude: float) -> bool:
        return magnitude > self.threshold

    def visualize(self, flow: np.ndarray, frame_size: tuple) -> np.ndarray:
        """Render optical flow as an HSV-colored image for debugging."""
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
        hsv[..., 0] = angle * 180 / np.pi / 2
        hsv[..., 1] = 255
        hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return cv2.resize(bgr, frame_size)

    def reset(self) -> None:
        self._prev_gray = None
