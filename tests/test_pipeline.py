import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class TestPoseFeatures:
    def test_feature_vector_length(self):
        from models.pose_extractor import PoseFeatures
        f = PoseFeatures()
        vec = f.to_vector()
        assert vec.shape == (7,)

    def test_feature_vector_dtype(self):
        from models.pose_extractor import PoseFeatures
        f = PoseFeatures(body_aspect_ratio=1.5, torso_vertical_angle=45.0)
        vec = f.to_vector()
        assert vec.dtype == np.float32

    def test_landmarks_visible_flag(self):
        from models.pose_extractor import PoseFeatures
        f = PoseFeatures(landmarks_visible=True)
        assert f.to_vector()[-1] == 1.0
        f2 = PoseFeatures(landmarks_visible=False)
        assert f2.to_vector()[-1] == 0.0


class TestOpticalFlow:
    def test_first_frame_returns_zero(self):
        from models.optical_flow import OpticalFlowAnalyzer
        import numpy as np
        analyzer = OpticalFlowAnalyzer()
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mag, flow = analyzer.compute(dummy_frame)
        assert mag == 0.0

    def test_second_frame_returns_value(self):
        from models.optical_flow import OpticalFlowAnalyzer
        import numpy as np
        analyzer = OpticalFlowAnalyzer()
        frame1 = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        frame2 = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        analyzer.compute(frame1)
        mag, _ = analyzer.compute(frame2)
        assert mag >= 0.0

    def test_reset_clears_state(self):
        from models.optical_flow import OpticalFlowAnalyzer
        import numpy as np
        analyzer = OpticalFlowAnalyzer()
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        analyzer.compute(frame)
        analyzer.reset()
        mag, _ = analyzer.compute(frame)
        assert mag == 0.0


class TestDecisionEngine:
    def _make_engine(self):
        from models.decision_engine import FallDecisionEngine
        return FallDecisionEngine(
            yolo_conf_threshold=0.7,
            consecutive_frames_required=3,
            inactivity_seconds=5.0,
        )

    def test_normal_decision_for_empty_signals(self):
        from models.pose_extractor import PoseFeatures
        from models.temporal_classifier import LABEL_NORMAL
        engine = self._make_engine()
        features = PoseFeatures()
        result = engine.decide([], features, 0.0, LABEL_NORMAL, 0.0)
        assert result.event == "normal"

    def test_fall_requires_consecutive_frames(self):
        from models.pose_extractor import PoseFeatures
        from models.temporal_classifier import LABEL_FALL
        engine = self._make_engine()
        features = PoseFeatures(
            landmarks_visible=True,
            torso_vertical_angle=10.0,
            body_aspect_ratio=0.3,
        )
        fall_detection = [{"class_id": 1, "conf": 0.9, "class_name": "fall"}]
        results = []
        for _ in range(5):
            r = engine.decide(fall_detection, features, 0.0, LABEL_FALL, 0.9)
            results.append(r.event)
        assert "fall" in results

    def test_reset_clears_consecutive_count(self):
        from models.pose_extractor import PoseFeatures
        from models.temporal_classifier import LABEL_NORMAL
        engine = self._make_engine()
        engine._consecutive_fall_count = 10
        engine.reset()
        assert engine._consecutive_fall_count == 0


class TestTemporalClassifier:
    def test_empty_buffer_returns_normal(self):
        from models.temporal_classifier import TemporalClassifier, LABEL_NORMAL
        clf = TemporalClassifier(window_frames=10)
        class_id, conf = clf.predict()
        assert class_id == LABEL_NORMAL
        assert conf == 0.0

    def test_fit_and_predict(self):
        from models.temporal_classifier import TemporalClassifier, LABEL_NORMAL, LABEL_FALL
        clf = TemporalClassifier(window_frames=5)
        feature_dim = 7
        n = 100
        X = np.random.rand(n, 5 * feature_dim).astype(np.float32)
        y = np.array([LABEL_NORMAL] * 50 + [LABEL_FALL] * 50)
        clf.fit(X, y)
        for _ in range(5):
            clf.push(np.random.rand(feature_dim).astype(np.float32))
        class_id, conf = clf.predict()
        from models.temporal_classifier import LABEL_NEAR_FALL, LABEL_INACTIVITY
        assert class_id in (LABEL_NORMAL, LABEL_NEAR_FALL, LABEL_FALL, LABEL_INACTIVITY)
        assert 0.0 <= conf <= 1.0

    def test_save_and_load(self, tmp_path):
        from models.temporal_classifier import TemporalClassifier, LABEL_NORMAL, LABEL_FALL
        clf = TemporalClassifier(window_frames=5)
        feature_dim = 7
        X = np.random.rand(60, 5 * feature_dim).astype(np.float32)
        y = np.array([LABEL_NORMAL] * 30 + [LABEL_FALL] * 30)
        clf.fit(X, y)
        save_path = str(tmp_path / "clf.pkl")
        clf.save(save_path)
        clf2 = TemporalClassifier(window_frames=5)
        clf2.load(save_path)
        assert clf2._is_fitted


class TestAugmentation:
    def test_augment_returns_same_shape(self):
        from data.preprocessing.augmentation import augment_image
        import numpy as np
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        aug = augment_image(img)
        assert aug.shape == img.shape

    def test_augment_flipped_differs(self):
        from data.preprocessing.augmentation import augment_image
        import numpy as np
        import random
        random.seed(0)
        img = np.arange(640 * 640 * 3, dtype=np.uint8).reshape(640, 640, 3)
        results = set()
        for _ in range(10):
            aug = augment_image(img)
            results.add(aug[0, 0, 0])
        assert len(results) > 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
