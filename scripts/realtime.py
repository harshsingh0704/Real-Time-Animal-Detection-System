from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np


def _extend_sys_path() -> None:
    """Ensure the project root is importable when running as a script."""
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


_extend_sys_path()

from app import AnimalDetector, get_default_config  # noqa: E402
from app.logger import get_logger  # noqa: E402
from app.utils import get_system_info  # noqa: E402


logger = get_logger(__name__)


def main() -> None:
    """Run real-time animal detection from the default webcam."""
    logger.info("Starting realtime webcam detection.")
    logger.info("System info: %s", get_system_info())

    config = get_default_config()
    detector = AnimalDetector(config)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("Could not open webcam (index 0).")
        print("Error: Could not open webcam. Please check your camera and try again.")
        cap.release()
        return

    prev_time = time.time()
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                logger.warning("Failed to read frame from webcam.")
                break

            # Resize frame for CPU optimization (max dimension 640px)
            h, w = frame.shape[:2]
            if max(h, w) > 640:
                scale = 640 / max(h, w)
                frame = cv2.resize(
                    frame,
                    (int(w * scale), int(h * scale)),
                    interpolation=cv2.INTER_LINEAR,
                )

            start_loop = time.perf_counter()
            result = detector.predict(frame)
            annotated = result["annotated_frame"]

            current_time = time.time()
            fps = 1.0 / (current_time - prev_time) if current_time != prev_time else 0.0
            prev_time = current_time

            cv2.putText(
                annotated,
                f"FPS: {fps:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Real-Time Animal Detection - Press 'q' to quit", annotated)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                logger.info("User requested exit via 'q' key.")
                break

            loop_time = time.perf_counter() - start_loop
            if loop_time < 0:
                logger.debug("Negative loop time encountered (likely clock issue).")

    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received, shutting down gracefully.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Webcam released and OpenCV windows destroyed.")


if __name__ == "__main__":
    main()

