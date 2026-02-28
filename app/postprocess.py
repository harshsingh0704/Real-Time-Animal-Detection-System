from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class Detection:
    """Structured representation of a single detection."""

    label: str
    confidence: float
    bbox: np.ndarray  # [x1, y1, x2, y2]


def summarize_detections(detections: List[Detection]) -> List[str]:
    """
    Convert detections into a human-readable list.

    Each entry contains the label and confidence, suitable for logs or UI.
    """
    summary: List[str] = []
    for det in detections:
        summary.append(f"{det.label} ({det.confidence:.2f})")
    return summary

