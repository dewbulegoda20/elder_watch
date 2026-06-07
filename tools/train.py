import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.trainer import YOLOTrainer, TemporalClassifierTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Elder Watch models")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument(
        "--skip-yolo",
        action="store_true",
        help="Skip YOLO training and use existing weights (provide --weights)",
    )
    parser.add_argument("--weights", default=None, help="Existing YOLO weights path (used with --skip-yolo)")
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    processed_dir = config["data"]["processed_dir"]
    dataset_yaml = config["data"]["yolo_dataset_yaml"]
    train_dir = Path(config["output"]["train_dir"])
    classifier_path = str(train_dir / "temporal_classifier.pkl")

    if args.skip_yolo:
        if not args.weights:
            logger.error("--skip-yolo requires --weights <path>")
            sys.exit(1)
        best_weights = Path(args.weights)
        logger.info("Skipping YOLO training, using: %s", best_weights)
    else:
        trainer = YOLOTrainer(config)
        best_weights = trainer.train(dataset_yaml)

    logger.info("Training temporal classifier...")
    tc_trainer = TemporalClassifierTrainer(config)
    tc_trainer.build_and_train(
        processed_dir=processed_dir,
        yolo_weights=str(best_weights),
        classifier_save_path=classifier_path,
    )

    logger.info("Training complete.")
    logger.info("  YOLO weights: %s", best_weights)
    logger.info("  Temporal classifier: %s", classifier_path)
    logger.info("Next: python tools/evaluate.py --weights %s", best_weights)


if __name__ == "__main__":
    main()
