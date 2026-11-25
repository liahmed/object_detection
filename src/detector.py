from pathlib import Path
from typing import Any

import numpy as np
from ultralytics import YOLO

from config import CONFIDENCE_THRESHOLD, MODEL_PATH


class ObjectDetector:
    """Load a YOLO model and return detections for OpenCV frames."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("Confidence threshold must be between 0 and 1.")

        model_path.parent.mkdir(parents=True, exist_ok=True)
        self.confidence_threshold = confidence_threshold
        self.model = YOLO(str(model_path))

    def run_inference(self, frame: np.ndarray) -> list[dict[str, Any]]:
        """Return detections as dictionaries containing bbox, class, and confidence."""
        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            verbose=False,
        )
        detections: list[dict[str, Any]] = []

        for result in results:
            if result.boxes is None:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            confidences = result.boxes.conf.cpu().numpy()

            for bbox, class_id, confidence in zip(boxes, class_ids, confidences):
                if float(confidence) < self.confidence_threshold:
                    continue
                detections.append(
                    {
                        "bbox": tuple(float(value) for value in bbox),
                        "class_name": str(result.names[class_id]),
                        "class_id": int(class_id),
                        "confidence": float(confidence),
                    }
                )

        return detections
