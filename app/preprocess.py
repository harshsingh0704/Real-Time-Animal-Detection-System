from __future__ import annotations

import cv2
import numpy as np


def preprocess_image(
    image: np.ndarray,
    image_size: int,
) -> np.ndarray:
    """
    Basic preprocessing for YOLOv8.

    Ultralytics models can internally handle resizing and normalization,
    but we ensure the input is a valid BGR image and optionally resize it
    to control memory usage on CPU.
    """
    if image is None:
        raise ValueError("Input image is None.")

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    h, w = image.shape[:2]
    if max(h, w) > image_size * 1.5:
        scale = image_size / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    return image


def load_image_from_path(path: str) -> np.ndarray:
    """Load an image from disk using OpenCV with basic validation."""
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Could not read image from path: {path}")
    return image

