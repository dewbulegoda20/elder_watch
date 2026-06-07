import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class CAUCAFallLoader:
    """Loader for the CAUCAFall dataset.

    CAUCAFall contains RGB video recordings from 10 subjects performing:
    - 5 types of falls
    - 5 types of activities of daily living (ADL)
    Captured in uncontrolled home environments with realistic occlusion
    and varying lighting conditions.

    Reference: Giraldo-Forero et al., Data in Brief, vol. 45, p. 108672, 2022.

    Place the extracted folder at: data/raw/caucafall/

    Expected structure:
        caucafall/
            falls/
                <subject_folders or directly video files>
            adl/
                <subject_folders or directly video files>
    """

    def __init__(self, dataset_root: str):
        self.root = Path(dataset_root)
        if not self.root.exists():
            raise FileNotFoundError(
                f"CAUCAFall dataset not found at {self.root}. "
                "Download from the paper supplementary (Data in Brief, vol. 45, "
                "p. 108672, 2022) and extract to data/raw/caucafall/"
            )

    def scan(self) -> list[dict]:
        """Scan the CAUCAFall root and return video records.

        Each record: {path, label, split}.
        """
        records = []
        video_extensions = {".avi", ".mp4", ".mov", ".mkv"}

        fall_dir = self.root / "falls"
        adl_dir = self.root / "adl"

        for label, search_dir in [("fall", fall_dir), ("adl", adl_dir)]:
            if not search_dir.exists():
                logger.warning("CAUCAFall: expected directory not found: %s", search_dir)
                continue
            for video_path in sorted(search_dir.rglob("*")):
                if video_path.suffix.lower() in video_extensions:
                    records.append({"path": str(video_path), "label": label, "split": None})

        # Fallback: scan root with name-based heuristics
        if not records:
            logger.warning(
                "CAUCAFall: standard fall/adl subdirs not found, falling back to name heuristic"
            )
            for video_path in sorted(self.root.rglob("*")):
                if video_path.suffix.lower() in video_extensions:
                    name = video_path.name.lower()
                    label = "fall" if "fall" in name else "adl"
                    records.append({"path": str(video_path), "label": label, "split": None})

        logger.info(
            "CAUCAFall scan: %d videos (%d fall, %d adl)",
            len(records),
            sum(1 for r in records if r["label"] == "fall"),
            sum(1 for r in records if r["label"] == "adl"),
        )
        return records
