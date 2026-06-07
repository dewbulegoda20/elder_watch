import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class KFallLoader:
    """Loader for the KFall dataset.

    KFall contains 5,075 motion sequences from 32 subjects:
    - 2,729 activities of daily living (ADL) across 21 categories
    - 2,346 falling events across 15 categories

    Download from: https://sites.google.com/view/kfalldataset
    Place the extracted folder at: data/raw/kfall/

    Expected directory structure after extraction:
        kfall/
            Subject01/
                Task01/  (fall tasks: T01-T15 are falls, T16-T36 are ADL)
                    <video_or_frame_files>
            Subject02/
            ...
    """

    FALL_TASK_RANGE = range(1, 16)
    ADL_TASK_RANGE = range(16, 37)

    def __init__(self, dataset_root: str):
        self.root = Path(dataset_root)
        if not self.root.exists():
            raise FileNotFoundError(
                f"KFall dataset not found at {self.root}. "
                "Download from https://sites.google.com/view/kfalldataset "
                "and extract to data/raw/kfall/"
            )

    def _task_label(self, task_dir: Path) -> str:
        name = task_dir.name.lower()
        for i in self.FALL_TASK_RANGE:
            if f"task{i:02d}" in name or f"t{i:02d}" in name:
                return "fall"
        return "adl"

    def scan(self) -> list[dict]:
        """Scan the KFall root and return video/sequence records.

        Each record: {path, label, subject_id, task_id, split}.
        """
        records = []
        video_extensions = {".avi", ".mp4", ".mov", ".mkv"}

        subject_dirs = sorted(self.root.glob("Subject*")) or sorted(self.root.glob("subject*"))

        for subject_dir in subject_dirs:
            subject_id = subject_dir.name
            for task_dir in sorted(subject_dir.iterdir()):
                if not task_dir.is_dir():
                    continue
                label = self._task_label(task_dir)
                for video_path in task_dir.rglob("*"):
                    if video_path.suffix.lower() in video_extensions:
                        records.append(
                            {
                                "path": str(video_path),
                                "label": label,
                                "subject_id": subject_id,
                                "task_id": task_dir.name,
                                "split": None,
                            }
                        )

        logger.info(
            "KFall scan: %d videos (%d fall, %d adl)",
            len(records),
            sum(1 for r in records if r["label"] == "fall"),
            sum(1 for r in records if r["label"] == "adl"),
        )
        return records
