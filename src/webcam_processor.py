from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from config import OUTPUT_DIR
from src.annotator import annotate_frame
from src.detector import ObjectDetector
from src.reporting import DetectionSummary

WEBCAM_WIDTH = 1080
WEBCAM_HEIGHT = 1920
WEBCAM_FPS = 30


def _save_frame(frame: np.ndarray, output_path: Path) -> None:
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb_frame).save(output_path)


def _to_portrait_frame(frame: np.ndarray) -> np.ndarray:
    """Center-crop a camera frame to 9:16 and resize it to portrait HD."""
    height, width = frame.shape[:2]
    target_aspect = WEBCAM_WIDTH / WEBCAM_HEIGHT
    source_aspect = width / height

    if source_aspect > target_aspect:
        crop_width = round(height * target_aspect)
        left = (width - crop_width) // 2
        frame = frame[:, left : left + crop_width]
    elif source_aspect < target_aspect:
        crop_height = round(width / target_aspect)
        top = (height - crop_height) // 2
        frame = frame[top : top + crop_height, :]

    return cv2.resize(frame, (WEBCAM_WIDTH, WEBCAM_HEIGHT), interpolation=cv2.INTER_AREA)


def process_webcam(
    detector: ObjectDetector,
    camera_index: int = 0,
    save: bool = False,
) -> Path | None:
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, WEBCAM_WIDTH)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM_HEIGHT)
    capture.set(cv2.CAP_PROP_FPS, WEBCAM_FPS)

    writer: cv2.VideoWriter | None = None
    output_path: Path | None = None
    summary = DetectionSummary()

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_path = OUTPUT_DIR / f"webcam_annotated_{timestamp}.mp4"

    window_name = "YOLOv8 Webcam - Q: quit, S: snapshot"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 540, 960)

    try:
        while True:
            success, frame = capture.read()
            if not success:
                raise RuntimeError("Could not read a frame from the webcam.")

            frame = _to_portrait_frame(frame)
            detections = detector.run_inference(frame)
            summary.add(detections)
            annotated = annotate_frame(frame, detections)

            if save and writer is None:
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    WEBCAM_FPS,
                    (WEBCAM_WIDTH, WEBCAM_HEIGHT),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Could not create output video: {output_path}")

            if writer is not None:
                writer.write(annotated)

            cv2.imshow(window_name, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("s"), ord("S")):
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                snapshot_path = OUTPUT_DIR / f"webcam_snapshot_{timestamp}.jpg"
                _save_frame(annotated, snapshot_path)
                print(f"Saved webcam snapshot: {snapshot_path}")
            elif key in (ord("q"), ord("Q")):
                break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    summary.print(title="Webcam Summary")
    if output_path is not None:
        print(f"Saved webcam video: {output_path}")
    return output_path
