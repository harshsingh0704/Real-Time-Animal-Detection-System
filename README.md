## Real-Time Animal Detection & Species Classification (YOLOv8)

This project implements a **production-style, real-time animal detection system** using **YOLOv8**, **OpenCV**, and **Streamlit**.  
It is designed to run efficiently on **CPU**, with a clean architecture that can be **extended later to species-level classification**.

### 1. Features

- **Real-time webcam detection** (`scripts/realtime.py`)
- **Single-image detection** via CLI (`scripts/detect_image.py`)
- **Streamlit web UI** (`streamlit_app.py`)
- **Filters only animal classes** from the COCO dataset:
  - dog, cat, bird, horse, cow, sheep, elephant, bear, zebra, giraffe
- **Bounding boxes, labels, confidence scores, and inference time**
- **Logging** of predictions and errors to `logs/predictions.log`
- **CPU-optimized** and modular design
- **Future-ready structure** for custom species-level training

---

### 2. Project Structure

```text
animal-detection/
│
├── app/
│   ├── __init__.py
│   ├── config.py          # Global configuration (model path, threshold, device, classes)
│   ├── detector.py        # AnimalDetector class (YOLOv8 wrapper)
│   ├── preprocess.py      # Image loading and preprocessing utilities
│   ├── postprocess.py     # Detection structures and summarization
│   ├── logger.py          # Centralized logging configuration
│   ├── utils.py           # System info, directory helpers, training extension hook
│
├── scripts/
│   ├── realtime.py        # Webcam-based real-time detection
│   ├── detect_image.py    # CLI script for single-image detection
│
├── data/
│   ├── images/            # Placeholder for custom training images
│   ├── labels/            # Placeholder for custom training labels
│   └── data.yaml          # Example YOLO training configuration
│
├── logs/
│   └── predictions.log    # Created at runtime; contains detections and errors
│
├── streamlit_app.py       # Streamlit web application
├── requirements.txt
└── README.md
```

---

### 3. How YOLOv8 Works (Short Overview)

YOLOv8 is a modern object detection model from Ultralytics.  
Given an input image, the model:

- Splits the image into a grid of regions.
- Predicts **bounding boxes**, **objectness scores**, and **class probabilities**.
- Applies **Non-Max Suppression (NMS)** to keep the best bounding boxes.

In this project:

- We use **pretrained weights** (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`).
- We **do not train from scratch**; the model is used only for inference.
- We **filter detections** to only the supported animal classes.

---

### 4. Setup Instructions

#### 4.1. Prerequisites

- **Python 3.10+**
- A working **webcam** (for real-time detection)
- OS: Windows (tested), but Linux/macOS should also work with minor or no changes.

#### 4.2. Create and Activate Virtual Environment (Recommended)

```bash
cd "Animal detection"
python -m venv .venv
.venv\Scripts\activate  # On Windows
# source .venv/bin/activate  # On Linux/macOS
```

#### 4.3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

The first run may trigger **automatic download of YOLOv8 weights** by Ultralytics.

---

### 5. Running the Applications

#### 5.1. Streamlit Web App

```bash
streamlit run streamlit_app.py
```

Then open the URL printed by Streamlit (typically `http://localhost:8501`) in your browser.

**UI Features:**

- Title: **“🐾 Real-Time Animal Detection System”**
- Sidebar:
  - Confidence threshold slider
  - Model size selector (`n`, `s`, `m`)
- Main area:
  - Image upload component
  - Display of annotated image with bounding boxes
  - List of detected animals with confidence scores
  - Inference time in seconds

---

#### 5.2. Real-Time Webcam Detection

```bash
python scripts/realtime.py
```

- Opens a window with live webcam feed.
- Draws **bounding boxes and labels** for detected animals.
- Displays **FPS** in the top-left corner.
- **Press `q`** to exit.

If the webcam is not available, the script prints an error and exits gracefully.

---

#### 5.3. Single Image Detection (CLI)

```bash
python scripts/detect_image.py --image path/to/image.jpg
```

Options:

- `--save` — also saves an annotated image next to the input:

```bash
python scripts/detect_image.py --image path/to/image.jpg --save
```

Output:

- Prints detected animals with confidence scores.
- Shows the annotated image in an OpenCV window (press any key to close).
- Prints inference time in seconds.

---

### 6. Architecture & Modules

#### 6.1. Configuration (`app/config.py`)

- Defines `AppConfig` dataclass with:
  - `model_path`
  - `confidence_threshold`
  - `image_size`
  - `allowed_classes`
  - `device` (CPU)
- `get_default_config()` returns a CPU-optimized configuration and COCO animal classes.

#### 6.2. Detector (`app/detector.py`)

Implements the `AnimalDetector` class:

- `load_model()` — lazy loading of the YOLOv8 model.
- `preprocess_image()` — wraps shared preprocessing utilities.
- `filter_animals()` — keeps only specified COCO animal classes and filters by confidence.
- `annotate_frame()` — draws bounding boxes and labels on frames.
- `predict()` — end-to-end pipeline that:
  - Runs YOLOv8 inference on CPU.
  - Measures **inference time**.
  - Returns:
    ```python
    {
        "animals": [...],
        "confidence": [...],
        "inference_time": ...,
        "detections": [...],
        "annotated_frame": np.ndarray,
    }
    ```

#### 6.3. Preprocessing & Postprocessing

- `app/preprocess.py`:
  - Normalizes image shapes (handles grayscale / BGRA).
  - Optionally resizes large images for CPU performance.
  - Provides `load_image_from_path()` with error handling.

- `app/postprocess.py`:
  - Defines a `Detection` dataclass.
  - Provides `summarize_detections()` to format detections for logging/UI.

#### 6.4. Logging (`app/logger.py`)

- Central logger using `logging` with a `RotatingFileHandler`.
- Writes to `logs/predictions.log` and to console.
- Logs:
  - Detections (labels + confidences).
  - Inference times.
  - Warnings and errors (e.g., webcam errors, missing images).

#### 6.5. Utilities (`app/utils.py`)

- `get_system_info()` — basic environment information (platform, Python, Torch, CUDA).
- `ensure_directory()` — safe directory creation.
- `train_custom_species_model()` — **placeholder** for future training:
  - Documents how to call Ultralytics `YOLO().train()` with `data/data.yaml`.
  - Makes the project *training-ready* without enabling training by default.

---

### 7. Extending to Species-Level Classification

This project has a **dedicated extension point** for future training:

- `data/` directory:
  - `images/` — YOLO-format training images.
  - `labels/` — YOLO-format label files (`.txt` per image).
  - `data.yaml` — example config for Ultralytics training.

- `app/utils.py`:
  - `train_custom_species_model()` placeholder outlines how to:
    - Prepare data in YOLO format.
    - Adjust class names in `data/data.yaml`.
    - Call `model.train(...)` on CPU.

This lets you evolve the project from **generic animal detection** into a **fine-grained species classifier** with minimal refactoring.

---

### 8. Performance & CPU Optimization

- Uses the lightweight **YOLOv8 nano (`yolov8n.pt`)** by default.
- Default `image_size` is **640**, a good balance between accuracy and speed.
- Preprocessing **downsizes very large images** before inference to reduce CPU load.
- Webcam loop:
  - Measures **FPS** and inference time per frame.
  - Uses a single `AnimalDetector` instance reused across frames.

For slower machines:

- Use `model_size = "n"` in Streamlit sidebar.
- Reduce `image_size` in `app/config.py` if needed.

---

### 9. Logging & Monitoring

- All predictions and key events are logged to:
  - `logs/predictions.log`
- Example log entries:
  - Detected animals with confidence values.
  - Inference time per image/frame.
  - Errors such as:
    - Webcam not available.
    - Failed image reads.

You can tail this file in a terminal to observe the system in real time.

---

### 10. Future Improvements

- **Train custom species-level model** using your own dataset.
- Add a **separate Streamlit page** for batch image processing.
- Include **video file** detection script for offline video analysis.
- Add **Dockerfile** and CI pipeline for easier deployment.
- Integrate a **GPU switch** in config for servers with CUDA.
- Persist detections to a **database or CSV** for downstream analytics.

---

### 11. Commands Summary

- **Install dependencies:**

```bash
pip install -r requirements.txt
```

- **Run Streamlit app:**

```bash
streamlit run streamlit_app.py
```

- **Run real-time webcam detection:**

```bash
python scripts/realtime.py
```

- **Run single-image detection (CLI):**

```bash
python scripts/detect_image.py --image sample.jpg
```

Optionally save annotated output:

```bash
python scripts/detect_image.py --image sample.jpg --save
```

---

This project is structured to look and behave like a **final-year major project**:  
clean architecture, logging, configuration, extensibility, and deployment-ready entrypoints.

