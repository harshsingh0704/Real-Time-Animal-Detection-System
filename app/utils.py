from __future__ import annotations

import platform
from pathlib import Path
from typing import Any, Dict

from .logger import get_logger

logger = get_logger(__name__)

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


def get_system_info() -> Dict[str, Any]:
    """Return a small dictionary with system/runtime information."""
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "device_used": "cpu",
    }
    if _TORCH_AVAILABLE:
        info["torch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
    else:
        info["torch_version"] = "not installed"
        info["cuda_available"] = False
    return info


def ensure_directory(path: Path) -> None:
    """Create a directory if it does not already exist."""
    path.mkdir(parents=True, exist_ok=True)


def train_custom_species_model() -> None:
    """
    Placeholder for future custom species-level training.

    This function is intentionally left unimplemented so that the current
    project remains inference-only. In a future extension, you could:

    - Prepare a YOLO-format dataset under `data/images` and `data/labels`.
    - Define a `data/data.yaml` file with train/val paths and class names.
    - Use Ultralytics' training API:
        from ultralytics import YOLO
        model = YOLO('yolov8n.pt')
        model.train(data='data/data.yaml', epochs=..., imgsz=..., device='cpu')

    Keeping this function here clarifies the intended extension point for
    species classification or additional animal categories.
    """
    logger.info("train_custom_species_model() called - not implemented (inference only).")

