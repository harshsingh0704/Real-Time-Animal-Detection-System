from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class AppConfig:
    """Application-wide configuration for the animal detection system."""

    model_path: str
    confidence_threshold: float
    image_size: int
    allowed_classes: List[str]
    device: str


def get_default_config() -> AppConfig:
    """
    Return the default configuration for CPU-based inference.

    Uses model name "yolov8n.pt" so Ultralytics auto-downloads on first use.
    """
    model_path = "yolov8n.pt"

    # These are COCO animal classes that we want to keep.
    allowed_classes = [
        "dog",
        "cat",
        "bird",
        "horse",
        "cow",
        "sheep",
        "elephant",
        "bear",
        "zebra",
        "giraffe",
    ]

    return AppConfig(
        model_path=model_path,
        confidence_threshold=0.5,
        image_size=640,
        allowed_classes=allowed_classes,
        device="cpu",
    )


DEFAULT_CONFIG = get_default_config()

