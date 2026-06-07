import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import yaml
from tqdm import tqdm

logger = logging.getLogger(__name__)


class YOLOTrainer:
    """Manages YOLOv8 fine-tuning using the Ultralytics training API.

    Phase 1: Fine-tune on fall detection dataset with optional backbone freezing.
    Phase 2: Export to ONNX for downstream TFLite conversion.
    """

    def __init__(self, config: dict):
        self.config = config
        self.yolo_cfg = config["yolo"]
        self.output_dir = Path(config["output"]["train_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def train(self, dataset_yaml: str) -> Path:
        """Fine-tune YOLOv8 and return the path to the best weights."""
        from ultralytics import YOLO

        model = YOLO(self.yolo_cfg["model"])

        logger.info(
            "Starting YOLO training: model=%s, epochs=%d, batch=%d",
            self.yolo_cfg["model"],
            self.yolo_cfg["epochs"],
            self.yolo_cfg["batch_size"],
        )

        results = model.train(
            data=dataset_yaml,
            epochs=self.yolo_cfg["epochs"],
            imgsz=self.yolo_cfg["image_size"],
            batch=self.yolo_cfg["batch_size"],
            lr0=self.yolo_cfg["learning_rate"],
            weight_decay=self.yolo_cfg["weight_decay"],
            warmup_epochs=self.yolo_cfg["warmup_epochs"],
            patience=self.yolo_cfg["patience"],
            device=self.yolo_cfg["device"],
            workers=self.yolo_cfg["workers"],
            project=str(self.output_dir.parent),
            name=self.output_dir.name,
            exist_ok=True,
            pretrained=self.yolo_cfg["pretrained"],
            freeze=self.yolo_cfg.get("freeze_backbone_epochs", 0),
            verbose=True,
        )

        best_weights = self.output_dir / "weights" / "best.pt"
        if not best_weights.exists():
            # Ultralytics may write to a subdirectory
            candidates = list(self.output_dir.rglob("best.pt"))
            if candidates:
                best_weights = candidates[0]

        logger.info("Training complete. Best weights: %s", best_weights)
        return best_weights

    def export_onnx(self, weights_path: str) -> Path:
        """Export the trained YOLO model to ONNX format."""
        from ultralytics import YOLO

        model = YOLO(weights_path)
        export_path = model.export(format="onnx", imgsz=self.yolo_cfg["image_size"])
        logger.info("ONNX export: %s", export_path)
        return Path(export_path)


class TemporalClassifierTrainer:
    """Builds training data from frame sequences and trains the temporal classifier.

    Scans processed dataset images, runs pose extraction on each frame,
    assembles sliding-window feature sequences, and fits the classifier.
    """

    def __init__(self, config: dict):
        self.config = config
        self.window_frames = config["temporal"]["window_frames"]
        self.output_dir = Path(config["output"]["train_dir"])

    def build_and_train(
        self,
        processed_dir: str,
        yolo_weights: str,
        classifier_save_path: str,
    ) -> None:
        """Extract pose features from all training frames and train the classifier."""
        import cv2
        from models.pose_extractor import PoseFeatureExtractor
        from models.temporal_classifier import TemporalClassifier, LABEL_FALL, LABEL_NORMAL
        from models.yolo_detector import YOLODetector

        detector = YOLODetector(
            yolo_weights,
            conf_threshold=self.config["yolo"]["conf_threshold"],
            device=self.config["yolo"]["device"],
        )
        extractor = PoseFeatureExtractor(
            min_detection_confidence=self.config["pose"]["min_detection_confidence"],
            min_tracking_confidence=self.config["pose"]["min_tracking_confidence"],
            model_complexity=self.config["pose"]["model_complexity"],
        )
        classifier = TemporalClassifier(
            window_frames=self.window_frames,
            n_estimators=self.config["temporal"]["n_estimators"],
            max_depth=self.config["temporal"]["max_depth"],
            random_state=self.config["temporal"]["random_state"],
        )

        processed_path = Path(processed_dir)
        all_windows: list[np.ndarray] = []
        all_labels: list[int] = []

        for split in ("train", "val"):
            images_dir = processed_path / "images" / split
            labels_dir = processed_path / "labels" / split

            image_paths = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
            logger.info("Processing %d frames from %s split for pose extraction", len(image_paths), split)

            frame_buffer: list[np.ndarray] = []
            label_buffer: list[int] = []

            for img_path in tqdm(image_paths, desc=f"Pose extraction [{split}]"):
                frame = cv2.imread(str(img_path))
                if frame is None:
                    continue

                label_file = labels_dir / (img_path.stem + ".txt")
                if not label_file.exists():
                    continue
                class_id = int(label_file.read_text().split()[0])
                label = LABEL_FALL if class_id == 1 else LABEL_NORMAL

                crops = detector.get_person_crops(frame, min_conf=0.5)
                bbox = crops[0][0]["bbox"] if crops else None
                features = extractor.extract(frame, bbox=bbox)
                vec = features.to_vector()

                frame_buffer.append(vec)
                label_buffer.append(label)

                if len(frame_buffer) >= self.window_frames:
                    window = np.concatenate(frame_buffer[-self.window_frames:])
                    window_label = max(label_buffer[-self.window_frames:])
                    all_windows.append(window)
                    all_labels.append(window_label)

        if not all_windows:
            logger.warning("No windows collected — temporal classifier not trained")
            return

        X = np.array(all_windows)
        y = np.array(all_labels)
        logger.info("Fitting temporal classifier: X=%s, y distribution=%s", X.shape, dict(zip(*np.unique(y, return_counts=True))))
        classifier.fit(X, y)
        classifier.save(classifier_save_path)
        extractor.close()
