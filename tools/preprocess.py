import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loaders.fdd import FDDLoader
from data.loaders.kfall import KFallLoader
from data.loaders.caucafall import CAUCAFallLoader
from data.preprocessing.frame_extractor import FrameDatasetBuilder, split_records
from data.preprocessing.augmentation import augment_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess datasets for Elder Watch training")
    parser.add_argument("--config", default="configs/experiment.yaml")
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    data_cfg = config["data"]
    raw_dir = data_cfg["raw_dir"]
    processed_dir = data_cfg["processed_dir"]
    fps = data_cfg["fps"]
    image_size = data_cfg["image_size"]
    split_cfg = data_cfg["split"]
    aug_cfg = data_cfg["augmentation"]

    all_records = []

    if data_cfg["datasets"]["fdd"]["enabled"]:
        fdd_path = data_cfg["datasets"]["fdd"]["raw_path"]
        if Path(fdd_path).exists():
            records = FDDLoader(fdd_path).scan()
            all_records.extend(records)
        else:
            logger.warning("FDD path not found: %s — skipping. Run tools/download_datasets.py first.", fdd_path)

    if data_cfg["datasets"]["kfall"]["enabled"]:
        kfall_path = data_cfg["datasets"]["kfall"]["raw_path"]
        if Path(kfall_path).exists():
            records = KFallLoader(kfall_path).scan()
            all_records.extend(records)
        else:
            logger.warning("KFall path not found: %s — skipping.", kfall_path)

    if data_cfg["datasets"]["caucafall"]["enabled"]:
        caucafall_path = data_cfg["datasets"]["caucafall"]["raw_path"]
        if Path(caucafall_path).exists():
            records = CAUCAFallLoader(caucafall_path).scan()
            all_records.extend(records)
        else:
            logger.warning("CAUCAFall path not found: %s — skipping.", caucafall_path)

    if not all_records:
        logger.error("No dataset records found. Check data paths in configs/experiment.yaml.")
        sys.exit(1)

    logger.info("Total records before split: %d", len(all_records))
    all_records = split_records(
        all_records,
        train_ratio=split_cfg["train"],
        val_ratio=split_cfg["val"],
    )

    builder = FrameDatasetBuilder(
        records=all_records,
        processed_dir=processed_dir,
        target_fps=fps,
        image_size=image_size,
    )
    builder.build()

    logger.info("Augmenting training split...")
    augment_dataset(
        images_train_dir=str(Path(processed_dir) / "images" / "train"),
        labels_train_dir=str(Path(processed_dir) / "labels" / "train"),
        copies_per_sample=aug_cfg.get("copies_per_sample", 3) if isinstance(aug_cfg, dict) else 3,
        horizontal_flip=aug_cfg.get("horizontal_flip", True) if isinstance(aug_cfg, dict) else True,
        brightness_range=(0.6, 1.4),
        contrast_range=(0.6, 1.4),
        rotation_degrees=aug_cfg.get("rotation_degrees", 15) if isinstance(aug_cfg, dict) else 15,
        scale_range=(0.8, 1.2),
    )

    logger.info("Preprocessing complete. Processed data at: %s", processed_dir)


if __name__ == "__main__":
    main()
