from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from app import AnimalDetector, AppConfig, get_default_config
from app.logger import get_logger


logger = get_logger(__name__)


def _build_config(confidence: float, model_size: str) -> AppConfig:
    base_config = get_default_config()
    model_path = f"yolov8{model_size}.pt"

    return AppConfig(
        model_path=model_path,
        confidence_threshold=confidence,
        image_size=base_config.image_size,
        allowed_classes=base_config.allowed_classes,
        device=base_config.device,
    )


def _pil_to_cv2(image: Image.Image) -> np.ndarray:
    rgb = np.array(image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr


def main() -> None:
    st.set_page_config(
        page_title="Real-Time Animal Detection",
        layout="wide",
    )

    st.title("🐾 Real-Time Animal Detection System")
    st.write(
        "Upload an image, and the system will detect supported animals using a YOLOv8 model."
    )

    with st.sidebar:
        st.header("Settings")
        confidence = st.slider(
            "Confidence threshold",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
        )
        model_size = st.selectbox(
            "Model size",
            options=["n", "s", "m"],
            index=0,
            help="Larger models are more accurate but slower on CPU.",
        )

        st.markdown("---")
        st.markdown(
            "Supported animals:\n\n"
            "- dog, cat, bird, horse, cow\n"
            "- sheep, elephant, bear, zebra, giraffe"
        )

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is None:
        st.info("Please upload an image to start detection.")
        return

    try:
        image_bytes = uploaded_file.read()
        pil_image = Image.open(BytesIO(image_bytes))
    except Exception as exc:
        logger.error("Failed to read uploaded image: %s", exc)
        st.error("Could not read the uploaded image. Please try another file.")
        return

    st.image(pil_image, caption="Uploaded image", use_container_width=True)

    config = _build_config(confidence, model_size)
    detector = AnimalDetector(config)

    bgr_frame = _pil_to_cv2(pil_image)
    result = detector.predict(bgr_frame)

    annotated_bgr = result["annotated_frame"]
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    animals = result["animals"]
    confidences = result["confidence"]
    inference_time = result["inference_time"]

    st.subheader("Detections")
    col1, col2 = st.columns([2, 1])

    with col1:
        st.image(annotated_rgb, caption="Detections", use_container_width=True)

    with col2:
        if animals:
            st.markdown("**Detected animals:**")
            for label, conf in zip(animals, confidences):
                st.write(f"- {label}: {conf:.2f}")
        else:
            st.write("No animals detected.")

        st.markdown(f"**Inference time:** {inference_time:.3f} seconds")

        # 🔥 Professional metrics section
        st.metric("Inference Time (ms)", round(inference_time * 1000, 2))
        st.success(f"Detected {len(animals)} animals")

        st.write("### Detected Animals:")
        for animal in animals:
            st.write(f"- {animal}")


if __name__ == "__main__":
    main()