from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from config import OUTPUT_DIR
from src.annotator import annotate_frame
from src.detector import ObjectDetector
from src.reporting import print_detection_summary


def _save_image(frame: np.ndarray, output_path: Path) -> None:
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb_frame).save(output_path)


def process_image(
    detector: ObjectDetector,
    input_path: Path,
    save: bool = False,
    display: bool = True,
) -> Path | None:
    if not input_path.is_file():
        raise FileNotFoundError(f"Image file not found: {input_path}")

    frame = cv2.imread(str(input_path))
    if frame is None:
        raise ValueError(f"Could not read image: {input_path}")

    detections: list[dict[str, Any]] = detector.run_inference(frame)
    annotated = annotate_frame(frame, detections)
    output_path: Path | None = None

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_path = OUTPUT_DIR / f"{input_path.stem}_annotated_{timestamp}{input_path.suffix}"
        _save_image(annotated, output_path)
        print(f"Saved annotated image: {output_path}")

    print_detection_summary(detections, title=f"Image Summary: {input_path.name}")

    if display:
        cv2.imshow("YOLOv8 Object Detection", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return output_path
