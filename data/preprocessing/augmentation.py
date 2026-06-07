import random
import logging
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


def augment_image(
    image: np.ndarray,
    horizontal_flip: bool = True,
    brightness_range: tuple = (0.6, 1.4),
    contrast_range: tuple = (0.6, 1.4),
    rotation_degrees: float = 15.0,
    scale_range: tuple = (0.8, 1.2),
) -> np.ndarray:
    """Apply random augmentations to a single image frame."""
    h, w = image.shape[:2]

    if horizontal_flip and random.random() > 0.5:
        image = cv2.flip(image, 1)

    brightness = random.uniform(*brightness_range)
    contrast = random.uniform(*contrast_range)
    image = cv2.convertScaleAbs(image, alpha=contrast, beta=(brightness - 1.0) * 128)

    angle = random.uniform(-rotation_degrees, rotation_degrees)
    scale = random.uniform(*scale_range)
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    image = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

    return image


def augment_dataset(
    images_train_dir: str,
    labels_train_dir: str,
    copies_per_sample: int = 3,
    **augment_kwargs,
) -> None:
    """Augment all training images in place by generating additional copies.

    Label files are copied unchanged because bounding boxes are full-frame
    (normalized 0.5 0.5 1.0 1.0) and are invariant to the augmentations applied.
    """
    images_dir = Path(images_train_dir)
    labels_dir = Path(labels_train_dir)

    original_images = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
    logger.info(
        "Augmenting %d training images with %d copies each", len(original_images), copies_per_sample
    )

    for img_path in tqdm(original_images, desc="Augmenting"):
        label_path = labels_dir / (img_path.stem + ".txt")
        if not label_path.exists():
            continue

        image = cv2.imread(str(img_path))
        if image is None:
            continue

        label_content = label_path.read_text()

        for copy_idx in range(copies_per_sample):
            aug_image = augment_image(image, **augment_kwargs)
            aug_name = f"{img_path.stem}_aug{copy_idx}{img_path.suffix}"
            cv2.imwrite(str(images_dir / aug_name), aug_image)
            (labels_dir / (img_path.stem + f"_aug{copy_idx}.txt")).write_text(label_content)

    logger.info("Augmentation complete")
