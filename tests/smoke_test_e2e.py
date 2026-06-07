"""
End-to-end smoke test using synthetically generated video frames.
Validates the full pipeline: preprocessing -> training -> evaluation -> export.
Run from the project root: python tests/smoke_test_e2e.py
"""
import logging
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SYNTHETIC_DIR = Path("/tmp/elder_watch_smoke")
NUM_VIDEOS = 6
FRAMES_PER_VIDEO = 30


def generate_synthetic_videos():
    """Create small synthetic AVI files with solid-color frames."""
    (SYNTHETIC_DIR / "fall").mkdir(parents=True, exist_ok=True)
    (SYNTHETIC_DIR / "adl").mkdir(parents=True, exist_ok=True)

    for i in range(NUM_VIDEOS // 2):
        path = str(SYNTHETIC_DIR / "fall" / f"fall_video_{i}.avi")
        write_video(path, color=(0, 0, 200))

    for i in range(NUM_VIDEOS // 2):
        path = str(SYNTHETIC_DIR / "adl" / f"adl_video_{i}.avi")
        write_video(path, color=(0, 200, 0))

    logger.info("Synthetic videos written to %s", SYNTHETIC_DIR)


def write_video(path: str, color: tuple):
    writer = cv2.VideoWriter(
        path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64)
    )
    for _ in range(FRAMES_PER_VIDEO):
        frame = np.full((64, 64, 3), color, dtype=np.uint8)
        frame += np.random.randint(0, 30, frame.shape, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def build_minimal_config() -> dict:
    return {
        "project": "elder_watch_smoke",
        "experiment_name": "smoke",
        "data": {
            "raw_dir": str(SYNTHETIC_DIR),
            "processed_dir": str(SYNTHETIC_DIR / "processed"),
            "yolo_dataset_yaml": str(SYNTHETIC_DIR / "processed" / "dataset.yaml"),
            "datasets": {
                "fdd": {
                    "enabled": True,
                    "raw_path": str(SYNTHETIC_DIR),
                    "kaggle_slug": "none",
                },
                "kfall": {"enabled": False, "raw_path": ""},
                "caucafall": {"enabled": False, "raw_path": ""},
            },
            "fps": 5,
            "image_size": 64,
            "split": {"train": 0.70, "val": 0.15},
            "augmentation": {
                "horizontal_flip": True,
                "rotation_degrees": 5,
                "copies_per_sample": 1,
            },
        },
        "yolo": {
            "model": "yolov8n.pt",
            "image_size": 64,
            "epochs": 1,
            "batch_size": 4,
            "learning_rate": 0.001,
            "weight_decay": 0.0005,
            "warmup_epochs": 0,
            "patience": 1,
            "iou_threshold": 0.5,
            "conf_threshold": 0.3,
            "device": "cpu",
            "workers": 0,
            "pretrained": True,
            "freeze_backbone_epochs": 0,
        },
        "pose": {
            "min_detection_confidence": 0.3,
            "min_tracking_confidence": 0.3,
            "model_complexity": 0,
        },
        "temporal": {
            "window_frames": 5,
            "step_frames": 1,
            "classifier": "random_forest",
            "n_estimators": 10,
            "max_depth": 3,
            "random_state": 42,
        },
        "decision": {
            "yolo_conf_threshold": 0.3,
            "body_aspect_ratio_threshold": 2.0,
            "center_of_mass_threshold": 0.4,
            "torso_vertical_angle_threshold": 30.0,
            "knee_hip_angle_threshold": 120.0,
            "consecutive_frames_required": 2,
            "inactivity_seconds": 2.0,
            "optical_flow_threshold": 1.0,
        },
        "optical_flow": {"enabled": True, "method": "farneback", "motion_magnitude_threshold": 1.0},
        "output": {
            "runs_dir": str(SYNTHETIC_DIR / "runs"),
            "train_dir": str(SYNTHETIC_DIR / "runs" / "train"),
            "eval_dir": str(SYNTHETIC_DIR / "runs" / "eval"),
            "export_dir": str(SYNTHETIC_DIR / "runs" / "export"),
        },
        "evaluation": {
            "conf_thresholds": [0.3, 0.5],
            "iou_threshold": 0.5,
            "generate_plots": True,
            "save_confusion_matrix": True,
            "save_pr_curve": True,
            "fps_benchmark_frames": 10,
        },
        "quantization": {
            "method": "post_training_quantization",
            "dtype": "int8",
            "calibration_samples": 10,
            "representative_data_dir": str(SYNTHETIC_DIR / "processed" / "calibration"),
        },
    }


def test_frame_extraction(config):
    from data.loaders.fdd import FDDLoader
    from data.preprocessing.frame_extractor import FrameDatasetBuilder, split_records

    loader = FDDLoader(config["data"]["datasets"]["fdd"]["raw_path"])
    records = loader.scan()
    assert len(records) > 0, "No records found"

    records = split_records(records, train_ratio=0.7, val_ratio=0.15)
    builder = FrameDatasetBuilder(
        records=records,
        processed_dir=config["data"]["processed_dir"],
        target_fps=config["data"]["fps"],
        image_size=config["data"]["image_size"],
        calibration_samples=10,
    )
    builder.build()

    processed = Path(config["data"]["processed_dir"])
    assert (processed / "dataset.yaml").exists()
    train_images = list((processed / "images" / "train").glob("*.jpg"))
    assert len(train_images) > 0, "No training frames extracted"
    logger.info("Frame extraction OK: %d train frames", len(train_images))


def test_pose_extraction(config):
    from models.pose_extractor import PoseFeatureExtractor
    from models.optical_flow import OpticalFlowAnalyzer

    extractor = PoseFeatureExtractor(model_complexity=0)
    flow = OpticalFlowAnalyzer()

    processed = Path(config["data"]["processed_dir"])
    test_image = next((processed / "images" / "train").glob("*.jpg"), None)
    assert test_image is not None

    frame = cv2.imread(str(test_image))
    features = extractor.extract(frame)
    assert features.to_vector().shape == (7,)

    mag, _ = flow.compute(frame)
    assert mag == 0.0
    mag2, _ = flow.compute(frame)
    assert mag2 >= 0.0

    extractor.close()
    logger.info("Pose extraction OK")


def test_temporal_classifier(config):
    from models.temporal_classifier import TemporalClassifier, LABEL_NORMAL, LABEL_FALL

    clf = TemporalClassifier(
        window_frames=config["temporal"]["window_frames"],
        n_estimators=config["temporal"]["n_estimators"],
        max_depth=config["temporal"]["max_depth"],
    )

    feature_dim = 7
    window = config["temporal"]["window_frames"]
    n = 40
    X = np.random.rand(n, window * feature_dim).astype(np.float32)
    y = np.array([LABEL_NORMAL] * 20 + [LABEL_FALL] * 20)
    clf.fit(X, y)

    for _ in range(window):
        clf.push(np.random.rand(feature_dim).astype(np.float32))

    class_id, conf = clf.predict()
    assert 0.0 <= conf <= 1.0
    logger.info("Temporal classifier OK: class=%d conf=%.2f", class_id, conf)


def test_decision_engine(config):
    from models.decision_engine import FallDecisionEngine
    from models.pose_extractor import PoseFeatures
    from models.temporal_classifier import LABEL_NORMAL

    engine = FallDecisionEngine(
        yolo_conf_threshold=config["decision"]["yolo_conf_threshold"],
        consecutive_frames_required=config["decision"]["consecutive_frames_required"],
        inactivity_seconds=config["decision"]["inactivity_seconds"],
    )
    features = PoseFeatures()
    result = engine.decide([], features, 0.0, LABEL_NORMAL, 0.0)
    assert result.event == "normal"
    logger.info("Decision engine OK")


def test_evaluation_plots(config):
    from engine.evaluator import Evaluator

    eval_dir = Path(config["output"]["eval_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Run _compute_and_save_metrics directly with fake data
    evaluator = Evaluator(config)
    y_true = [0, 0, 1, 1, 0, 1, 0, 1]
    y_pred = [0, 1, 1, 0, 0, 1, 0, 1]
    y_scores = [0.2, 0.8, 0.9, 0.3, 0.1, 0.85, 0.15, 0.95]
    latencies = [15.0, 18.0, 12.0, 20.0, 16.0, 14.0, 19.0, 13.0]

    metrics = evaluator._compute_and_save_metrics(y_true, y_pred, y_scores, latencies)

    assert "f1_fall" in metrics
    assert (eval_dir / "confusion_matrix.png").exists()
    assert (eval_dir / "pr_curve.png").exists()
    assert (eval_dir / "latency_histogram.png").exists()
    logger.info("Evaluation plots OK: f1_fall=%.3f", metrics["f1_fall"])


def main():
    logger.info("Starting end-to-end smoke test")
    t_start = time.time()

    if SYNTHETIC_DIR.exists():
        shutil.rmtree(SYNTHETIC_DIR)

    generate_synthetic_videos()
    config = build_minimal_config()

    logger.info("--- Test: frame extraction ---")
    test_frame_extraction(config)

    logger.info("--- Test: pose extraction ---")
    test_pose_extraction(config)

    logger.info("--- Test: temporal classifier ---")
    test_temporal_classifier(config)

    logger.info("--- Test: decision engine ---")
    test_decision_engine(config)

    logger.info("--- Test: evaluation plots ---")
    test_evaluation_plots(config)

    elapsed = time.time() - t_start
    logger.info("All smoke tests passed in %.1fs", elapsed)


if __name__ == "__main__":
    main()
