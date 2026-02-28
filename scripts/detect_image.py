from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import cv2


def _extend_sys_path() -> None:
    """Ensure the project root is importable when running as a script."""
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


_extend_sys_path()

from app import AnimalDetector, get_default_config  # noqa: E402
from app.logger import get_logger  # noqa: E402
from app.preprocess import load_image_from_path  # noqa: E402


logger = get_logger(__name__)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect animals in a single image using YOLOv8."
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to the input image file.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save the annotated image next to the input file.",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv)
    image_path = args.image

    logger.info("Running image detection on: %s", image_path)

    config = get_default_config()
    detector = AnimalDetector(config)

    try:
        frame = load_image_from_path(image_path)
    except FileNotFoundError as exc:
        logger.error("Failed to load image: %s", exc)
        print(f"Error: {exc}")
        return

    result = detector.predict(frame)

    animals = result["animals"]
    confidences = result["confidence"]
    inference_time = result["inference_time"]

    if animals:
        print("Detected animals:")
        for label, conf in zip(animals, confidences):
            print(f"- {label}: {conf:.2f}")
    else:
        print("No animals detected.")

    print(f"Inference time: {inference_time:.3f} seconds")

    annotated = result["annotated_frame"]

    # Show the image in a window for quick inspection.
    window_title = "Animal Detection - Press any key to close"
    cv2.imshow(window_title, annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if args.save:
        output_path = str(Path(image_path).with_name(f"detected_{Path(image_path).name}"))
        cv2.imwrite(output_path, annotated)
        logger.info("Annotated image saved to: %s", output_path)
        print(f"Annotated image saved to: {output_path}")


if __name__ == "__main__":
    main()

