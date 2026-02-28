from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any, Dict, List

import cv2
import numpy as np
from ultralytics import YOLO

from .config import AppConfig, DEFAULT_CONFIG
from .logger import get_logger
from .postprocess import Detection, summarize_detections
from .preprocess import preprocess_image


logger = get_logger(__name__)


class AnimalDetector:
    """
    High-level interface around a YOLOv8 model for animal detection.

    The class is designed for CPU-friendly, real-time inference in both
    webcam and Streamlit environments.
    """

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config: AppConfig = config or DEFAULT_CONFIG
        self.model: YOLO | None = None
        logger.info("AnimalDetector initialized with config: %s", asdict(self.config))

    def load_model(self) -> None:
        """Lazily load the YOLO model into memory."""
        if self.model is not None:
            return

        logger.info("Loading YOLOv8 model from: %s", self.config.model_path)
        # Ultralytics will download the model if it does not exist.
        self.model = YOLO(self.config.model_path)
        logger.info("Model loaded successfully. Using device=%s", self.config.device)

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Delegate to the shared preprocessing utilities."""
        return preprocess_image(image, self.config.image_size)

    def filter_animals(
        self,
        results: Any,
    ) -> List[Detection]:
        """
        Filter detections to keep only configured animal classes.

        `results` is expected to be a Ultralytics `Results` object.
        """
        detections: List[Detection] = []

        if results is None or results.boxes is None:
            return detections

        names = results.names or {}
        boxes = results.boxes

        for box in boxes:
            cls_idx = int(box.cls.item())
            conf = float(box.conf.item())
            label = names.get(cls_idx, str(cls_idx))

            if label not in self.config.allowed_classes:
                continue

            if conf < self.config.confidence_threshold:
                continue

            bbox = box.xyxy.cpu().numpy().reshape(-1)  # [x1, y1, x2, y2]
            detections.append(Detection(label=label, confidence=conf, bbox=bbox))

        return detections

    def annotate_frame(
        self,
        frame: np.ndarray,
        detections: List[Detection],
    ) -> np.ndarray:
        """Draw bounding boxes and labels on an image."""
        annotated = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = det.bbox.astype(int)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{det.label} {det.confidence:.2f}"
            cv2.putText(
                annotated,
                label,
                (x1, max(y1 - 10, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

        return annotated

    def predict(
        self,
        frame: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Run a full prediction pipeline for a single frame.

        Returns a structured dictionary with:
            - animals: list of animal labels detected
            - confidence: list of confidence scores
            - inference_time: time in seconds
            - detections: internal Detection objects (for advanced uses)
            - annotated_frame: image with drawn bounding boxes
        """
        self.load_model()
        assert self.model is not None

        preprocessed = self.preprocess_image(frame)

        start = time.perf_counter()
        results_list = self.model.predict(
            preprocessed,
            imgsz=self.config.image_size,
            conf=self.config.confidence_threshold,
            device=self.config.device,
            verbose=False,
        )
        inference_time = time.perf_counter() - start

        if not results_list:
            logger.warning("YOLO returned no results.")
            detections: List[Detection] = []
        else:
            detections = self.filter_animals(results_list[0])

        annotated = self.annotate_frame(preprocessed, detections)
        animals = [d.label for d in detections]
        confidences = [d.confidence for d in detections]

        summary = summarize_detections(detections)
        if summary:
            logger.info(
                "Detections: %s | inference_time=%.3fs",
                ", ".join(summary),
                inference_time,
            )
        else:
            logger.info("No animals detected | inference_time=%.3fs", inference_time)

        return {
            "animals": animals,
            "confidence": confidences,
            "inference_time": inference_time,
            "detections": detections,
            "annotated_frame": annotated,
        }

