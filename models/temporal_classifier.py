import logging
import pickle
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

LABEL_NORMAL = 0
LABEL_NEAR_FALL = 1
LABEL_FALL = 2
LABEL_INACTIVITY = 3

LABEL_NAMES = {
    LABEL_NORMAL: "normal",
    LABEL_NEAR_FALL: "near_fall",
    LABEL_FALL: "fall",
    LABEL_INACTIVITY: "inactivity",
}


class TemporalClassifier:
    """Sliding-window classifier over sequences of pose feature vectors.

    Maintains a fixed-length deque of PoseFeatures.to_vector() outputs and
    feeds the concatenated window into a calibrated Random Forest. Calibration
    via Platt scaling ensures reliable probability estimates post-quantization.
    """

    FEATURE_DIM = 7

    def __init__(
        self,
        window_frames: int = 10,
        n_estimators: int = 200,
        max_depth: int = 10,
        random_state: int = 42,
    ):
        self.window_frames = window_frames
        self._buffer: deque = deque(maxlen=window_frames)

        base = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        )
        self._clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
        self._scaler = StandardScaler()
        self._is_fitted = False

    def push(self, feature_vector: np.ndarray) -> None:
        """Add a single-frame feature vector to the sliding window."""
        self._buffer.append(feature_vector.astype(np.float32))

    def predict(self) -> tuple[int, float]:
        """Predict class for the current window.

        Returns (class_id, confidence) or (LABEL_NORMAL, 0.0) if window is not full.
        """
        if len(self._buffer) < self.window_frames or not self._is_fitted:
            return LABEL_NORMAL, 0.0

        window = np.concatenate(list(self._buffer))
        window_scaled = self._scaler.transform(window.reshape(1, -1))
        probs = self._clf.predict_proba(window_scaled)[0]
        class_id = int(np.argmax(probs))
        confidence = float(probs[class_id])
        return class_id, confidence

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit scaler and classifier.

        Args:
            X: (N, window_frames * FEATURE_DIM) array of windowed feature sequences.
            y: (N,) integer class labels.
        """
        X_scaled = self._scaler.fit_transform(X)
        self._clf.fit(X_scaled, y)
        self._is_fitted = True
        logger.info(
            "TemporalClassifier fitted on %d samples, %d classes", len(y), len(np.unique(y))
        )

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"clf": self._clf, "scaler": self._scaler}, f)
        logger.info("TemporalClassifier saved to %s", path)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            state = pickle.load(f)
        self._clf = state["clf"]
        self._scaler = state["scaler"]
        self._is_fitted = True
        logger.info("TemporalClassifier loaded from %s", path)

    def reset(self) -> None:
        self._buffer.clear()
