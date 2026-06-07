import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loaders.fdd import download_fdd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Download Elder Watch datasets")
    parser.add_argument(
        "--dataset",
        choices=["fdd", "all"],
        default="fdd",
        help="Which dataset to download (KFall and CAUCAFall require manual download)",
    )
    parser.add_argument(
        "--output",
        default="data/raw",
        help="Directory to download datasets into",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.dataset in ("fdd", "all"):
        logger.info("Downloading FDD dataset...")
        path = download_fdd(args.output)
        logger.info("FDD ready at: %s", path)

    if args.dataset == "all":
        logger.info(
            "KFall: Register at https://sites.google.com/view/kfalldataset "
            "and extract to %s/kfall/",
            args.output,
        )
        logger.info(
            "CAUCAFall: Download from Data in Brief vol.45 p.108672 (2022) "
            "and extract to %s/caucafall/",
            args.output,
        )


if __name__ == "__main__":
    main()
