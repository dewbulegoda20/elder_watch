import cv2
import logging
import random
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


def extract_frames(
    video_path: str,
    output_dir: str,
    target_fps: int = 10,
    image_size: int = 640,
) -> list[str]:
    """Extract frames from a video at a target FPS and save as JPEG files.

    Returns a list of saved frame paths.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.warning("Cannot open video: %s", video_path)
        return []

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    interval = max(1, round(source_fps / target_fps))

    saved = []
    frame_idx = 0
    saved_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % interval == 0:
            resized = cv2.resize(frame, (image_size, image_size))
            out_name = output_path / f"frame_{saved_idx:06d}.jpg"
            cv2.imwrite(str(out_name), resized)
            saved.append(str(out_name))
            saved_idx += 1
        frame_idx += 1

    cap.release()
    return saved


def split_records(
    records: list[dict],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> list[dict]:
    """Assign train/val/test splits to records while keeping fall/adl ratios balanced."""
    random.seed(seed)

    fall_records = [r for r in records if r["label"] == "fall"]
    adl_records = [r for r in records if r["label"] == "adl"]

    def assign_splits(subset: list[dict]) -> list[dict]:
        shuffled = subset.copy()
        random.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        for i, rec in enumerate(shuffled):
            if i < n_train:
                rec["split"] = "train"
            elif i < n_train + n_val:
                rec["split"] = "val"
            else:
                rec["split"] = "test"
        return shuffled

    return assign_splits(fall_records) + assign_splits(adl_records)


class FrameDatasetBuilder:
    """Extracts frames from all video records and writes them into a YOLO-compatible layout.

    Output structure:
        processed_dir/
            images/
                train/  val/  test/
            labels/
                train/  val/  test/
            calibration/   (for INT8 quantization)
    """

    CLASSES = {0: "person", 1: "fall"}

    def __init__(
        self,
        records: list[dict],
        processed_dir: str,
        target_fps: int = 10,
        image_size: int = 640,
        calibration_samples: int = 500,
    ):
        self.records = records
        self.processed_dir = Path(processed_dir)
        self.target_fps = target_fps
        self.image_size = image_size
        self.calibration_samples = calibration_samples

    def build(self) -> None:
        for split in ("train", "val", "test"):
            (self.processed_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.processed_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        (self.processed_dir / "calibration").mkdir(parents=True, exist_ok=True)

        calibration_paths: list[str] = []

        for record in tqdm(self.records, desc="Extracting frames"):
            video_path = record["path"]
            label = record["label"]
            split = record["split"]

            temp_dir = self.processed_dir / "_tmp_frames" / Path(video_path).stem
            frame_paths = extract_frames(
                video_path, str(temp_dir), self.target_fps, self.image_size
            )

            image_out_dir = self.processed_dir / "images" / split
            label_out_dir = self.processed_dir / "labels" / split

            for frame_path in frame_paths:
                frame_name = Path(frame_path).name
                dest_img = image_out_dir / frame_name
                shutil.copy2(frame_path, dest_img)

                yolo_label = self._make_yolo_label(label)
                label_file = label_out_dir / (Path(frame_name).stem + ".txt")
                label_file.write_text(yolo_label)

                if label == "fall" and len(calibration_paths) < self.calibration_samples:
                    calibration_paths.append(str(dest_img))

            shutil.rmtree(temp_dir, ignore_errors=True)

        self._write_dataset_yaml()
        self._write_calibration_list(calibration_paths)
        logger.info("Dataset build complete at %s", self.processed_dir)

    def _make_yolo_label(self, label: str) -> str:
        # Full-frame bounding box: class cx cy w h (normalized)
        class_id = 1 if label == "fall" else 0
        return f"{class_id} 0.5 0.5 1.0 1.0\n"

    def _write_dataset_yaml(self) -> None:
        yaml_path = self.processed_dir / "dataset.yaml"
        content = (
            f"path: {self.processed_dir.resolve()}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"test: images/test\n"
            f"nc: 2\n"
            f"names: ['person', 'fall']\n"
        )
        yaml_path.write_text(content)

    def _write_calibration_list(self, paths: list[str]) -> None:
        cal_file = self.processed_dir / "calibration" / "image_list.txt"
        cal_file.write_text("\n".join(paths))
