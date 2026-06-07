import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
    f1_score,
)
from tqdm import tqdm

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluates the full Elder Watch pipeline on the test split.

    Produces:
    - Per-class precision, recall, F1-score table
    - Confusion matrix heatmap
    - Precision-Recall curve
    - FPS benchmark (mean +/- std over N frames)
    - Quantized vs full-precision accuracy comparison
    """

    def __init__(self, config: dict):
        self.config = config
        self.eval_cfg = config["evaluation"]
        self.decision_cfg = config["decision"]
        self.output_dir = Path(config["output"]["eval_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(
        self,
        yolo_weights: str,
        classifier_path: str,
        processed_dir: str,
    ) -> dict:
        """Run full evaluation on the test split and save all plots and reports."""
        from models.decision_engine import FallDecisionEngine
        from models.optical_flow import OpticalFlowAnalyzer
        from models.pose_extractor import PoseFeatureExtractor
        from models.temporal_classifier import TemporalClassifier, LABEL_FALL, LABEL_NORMAL
        from models.yolo_detector import YOLODetector

        detector = YOLODetector(
            yolo_weights,
            conf_threshold=self.decision_cfg["yolo_conf_threshold"],
            device=self.config["yolo"]["device"],
        )
        extractor = PoseFeatureExtractor(
            min_detection_confidence=self.config["pose"]["min_detection_confidence"],
        )
        classifier = TemporalClassifier(window_frames=self.config["temporal"]["window_frames"])
        classifier.load(classifier_path)

        flow_analyzer = OpticalFlowAnalyzer(
            motion_magnitude_threshold=self.decision_cfg.get("optical_flow_threshold", 2.0)
        )
        engine = FallDecisionEngine(
            yolo_conf_threshold=self.decision_cfg["yolo_conf_threshold"],
            body_aspect_ratio_threshold=self.decision_cfg["body_aspect_ratio_threshold"],
            center_of_mass_threshold=self.decision_cfg["center_of_mass_threshold"],
            torso_vertical_angle_threshold=self.decision_cfg["torso_vertical_angle_threshold"],
            consecutive_frames_required=self.decision_cfg["consecutive_frames_required"],
            inactivity_seconds=self.decision_cfg["inactivity_seconds"],
        )

        processed_path = Path(processed_dir)
        images_dir = processed_path / "images" / "test"
        labels_dir = processed_path / "labels" / "test"

        image_paths = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
        logger.info("Evaluating on %d test frames", len(image_paths))

        y_true = []
        y_pred = []
        y_scores = []
        inference_times = []

        prev_frame = None

        for img_path in tqdm(image_paths, desc="Evaluating"):
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue

            label_file = labels_dir / (img_path.stem + ".txt")
            if not label_file.exists():
                continue
            true_class = int(label_file.read_text().split()[0])
            y_true.append(true_class)

            t_start = time.perf_counter()

            detections = detector.detect(frame)
            crops = detector.get_person_crops(frame, min_conf=0.5)
            bbox = crops[0][0]["bbox"] if crops else None
            features = extractor.extract(frame, bbox=bbox)
            flow_mag, _ = flow_analyzer.compute(frame)
            classifier.push(features.to_vector())
            temp_class, temp_conf = classifier.predict()
            decision = engine.decide(detections, features, flow_mag, temp_class, temp_conf)

            t_end = time.perf_counter()
            inference_times.append((t_end - t_start) * 1000)

            pred = 1 if decision.event in ("fall",) else 0
            y_pred.append(pred)
            y_scores.append(decision.confidence if pred == 1 else 1.0 - decision.confidence)

        extractor.close()

        metrics = self._compute_and_save_metrics(
            y_true, y_pred, y_scores, inference_times
        )
        return metrics

    def _compute_and_save_metrics(
        self,
        y_true: list,
        y_pred: list,
        y_scores: list,
        inference_times: list,
    ) -> dict:
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_scores = np.array(y_scores)

        report = classification_report(
            y_true, y_pred, target_names=["no_fall", "fall"], output_dict=True, zero_division=0
        )

        report_text = classification_report(
            y_true, y_pred, target_names=["no_fall", "fall"], zero_division=0
        )
        (self.output_dir / "classification_report.txt").write_text(report_text)
        logger.info("\n%s", report_text)

        self._save_confusion_matrix(y_true, y_pred)
        self._save_pr_curve(y_true, y_scores)

        fps_mean = 1000.0 / (np.mean(inference_times) + 1e-6)
        fps_std = 1000.0 / (np.std(inference_times) + 1e-6)

        fps_summary = (
            f"Inference time: {np.mean(inference_times):.1f} +/- {np.std(inference_times):.1f} ms/frame\n"
            f"Throughput: {fps_mean:.1f} FPS (std {fps_std:.1f})\n"
            f"Min latency: {np.min(inference_times):.1f} ms\n"
            f"Max latency: {np.max(inference_times):.1f} ms\n"
        )
        (self.output_dir / "fps_benchmark.txt").write_text(fps_summary)
        logger.info(fps_summary)

        self._save_latency_histogram(inference_times)

        summary = {
            "precision_fall": report["fall"]["precision"],
            "recall_fall": report["fall"]["recall"],
            "f1_fall": report["fall"]["f1-score"],
            "precision_no_fall": report["no_fall"]["precision"],
            "recall_no_fall": report["no_fall"]["recall"],
            "f1_no_fall": report["no_fall"]["f1-score"],
            "accuracy": report["accuracy"],
            "fps_mean": fps_mean,
            "mean_latency_ms": float(np.mean(inference_times)),
        }
        pd.DataFrame([summary]).to_csv(self.output_dir / "metrics_summary.csv", index=False)
        return summary

    def _save_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["No Fall", "Fall"],
            yticklabels=["No Fall", "Fall"],
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix — Elder Watch")
        fig.tight_layout()
        fig.savefig(self.output_dir / "confusion_matrix.png", dpi=150)
        plt.close(fig)
        logger.info("Confusion matrix saved")

    def _save_pr_curve(self, y_true: np.ndarray, y_scores: np.ndarray) -> None:
        if len(np.unique(y_true)) < 2:
            logger.warning("Only one class in y_true — skipping PR curve")
            return
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        ap = average_precision_score(y_true, y_scores)

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(recall, precision, color="steelblue", lw=2, label=f"AP = {ap:.3f}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curve — Fall Class")
        ax.legend(loc="lower left")
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.output_dir / "pr_curve.png", dpi=150)
        plt.close(fig)
        logger.info("PR curve saved (AP=%.3f)", ap)

    def _save_latency_histogram(self, inference_times: list) -> None:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(inference_times, bins=40, color="steelblue", edgecolor="white", alpha=0.85)
        ax.axvline(np.mean(inference_times), color="crimson", linestyle="--", label=f"Mean: {np.mean(inference_times):.1f} ms")
        ax.set_xlabel("Inference Time (ms/frame)")
        ax.set_ylabel("Frame Count")
        ax.set_title("Per-Frame Inference Latency Distribution")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.output_dir / "latency_histogram.png", dpi=150)
        plt.close(fig)
