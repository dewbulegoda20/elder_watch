import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.evaluator import Evaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Elder Watch on the test split")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--weights", required=True, help="Path to trained YOLO .pt weights")
    parser.add_argument(
        "--classifier",
        default=None,
        help="Path to temporal_classifier.pkl (defaults to runs/train/temporal_classifier.pkl)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    classifier_path = args.classifier or str(
        Path(config["output"]["train_dir"]) / "temporal_classifier.pkl"
    )
    processed_dir = config["data"]["processed_dir"]

    evaluator = Evaluator(config)
    metrics = evaluator.evaluate(
        yolo_weights=args.weights,
        classifier_path=classifier_path,
        processed_dir=processed_dir,
    )

    logger.info("Evaluation results:")
    for k, v in metrics.items():
        logger.info("  %s: %.4f", k, v)

    eval_dir = config["output"]["eval_dir"]
    logger.info("Plots and reports saved to: %s", eval_dir)


if __name__ == "__main__":
    main()
