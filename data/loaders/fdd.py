import os
import shutil
import subprocess
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def download_fdd(output_dir: str, kaggle_slug: str = "tuyenldvn/falldataset-imvia") -> Path:
    """Download the Fall Detection Dataset from Kaggle.

    Requires ~/.kaggle/kaggle.json with valid credentials.
    Returns the path to the extracted dataset root.
    """
    output_path = Path(output_dir) / "fdd"
    output_path.mkdir(parents=True, exist_ok=True)

    if (output_path / ".download_complete").exists():
        logger.info("FDD already downloaded at %s", output_path)
        return output_path

    logger.info("Downloading FDD from Kaggle: %s", kaggle_slug)
    result = subprocess.run(
        ["kaggle", "datasets", "download", "-d", kaggle_slug, "-p", str(output_path), "--unzip"],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Kaggle download failed:\n{result.stderr}\n"
            "Ensure ~/.kaggle/kaggle.json exists with valid credentials."
        )

    (output_path / ".download_complete").touch()
    logger.info("FDD downloaded to %s", output_path)
    return output_path


class FDDLoader:
    """Loader for the Fall Detection Dataset (FDD).

    The FDD dataset contains 191 videos of indoor falls captured from
    multiple camera angles. This loader scans the extracted directory,
    separates fall and non-fall videos based on folder naming conventions,
    and returns structured metadata for the preprocessing pipeline.
    """

    FALL_KEYWORDS = ["fall", "Fall", "FALL"]
    ADL_KEYWORDS = ["adl", "normal", "walk", "stand", "sit", "ADL", "Normal"]

    def __init__(self, dataset_root: str):
        self.root = Path(dataset_root)
        if not self.root.exists():
            raise FileNotFoundError(
                f"FDD dataset not found at {self.root}. "
                "Run tools/download_datasets.py first."
            )

    def _is_fall(self, path: Path) -> bool:
        name = path.name.lower()
        return any(kw.lower() in name for kw in self.FALL_KEYWORDS)

    def scan(self) -> list[dict]:
        """Scan the dataset root and return a list of video records.

        Each record is a dict with keys: path, label, split.
        Label is 'fall' or 'adl'. Split is assigned later by the splitter.
        """
        records = []
        video_extensions = {".avi", ".mp4", ".mov", ".mkv"}

        for video_path in sorted(self.root.rglob("*")):
            if video_path.suffix.lower() not in video_extensions:
                continue
            label = "fall" if self._is_fall(video_path) else "adl"
            records.append({"path": str(video_path), "label": label, "split": None})

        logger.info(
            "FDD scan: %d total videos (%d fall, %d adl)",
            len(records),
            sum(1 for r in records if r["label"] == "fall"),
            sum(1 for r in records if r["label"] == "adl"),
        )
        return records
