import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deploy.tflite_exporter import TFLiteExporter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Export Elder Watch model to INT8 TFLite")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--weights", required=True, help="Path to trained YOLO .pt weights")
    parser.add_argument("--size", type=int, default=320, help="Input resolution for TFLite export")
    parser.add_argument("--benchmark", action="store_true", help="Run speed benchmark after export")
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    calibration_txt = str(
        Path(config["data"]["processed_dir"]) / "calibration" / "image_list.txt"
    )

    exporter = TFLiteExporter(config)
    tflite_path = exporter.export_yolo_to_tflite(
        yolo_weights=args.weights,
        calibration_images_txt=calibration_txt,
        output_size=args.size,
    )

    logger.info("Export complete: %s", tflite_path)

    if args.benchmark:
        results = exporter.benchmark_tflite(str(tflite_path), num_frames=200, input_size=args.size)
        logger.info("Benchmark: %.1f ms/frame  |  %.1f FPS", results["mean_ms"], results["fps_mean"])


if __name__ == "__main__":
    main()
