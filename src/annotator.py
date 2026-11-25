import colorsys
from typing import Any

import cv2
import numpy as np


def _class_color(class_id: int) -> tuple[int, int, int]:
    hue = (class_id * 0.618033988749895) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.78, 0.95)
    return int(blue * 255), int(green * 255), int(red * 255)


def annotate_frame(
    frame: np.ndarray,
    detections: list[dict[str, Any]],
) -> np.ndarray:
    """Draw class-colored boxes and confidence labels on a frame."""
    annotated = frame.copy()
    height, width = annotated.shape[:2]

    for detection in detections:
        x1, y1, x2, y2 = (int(round(value)) for value in detection["bbox"])
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))
        color = _class_color(int(detection["class_id"]))
        label = f'{detection["class_name"]} {detection["confidence"]:.0%}'

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
        )
        label_top = max(0, y1 - text_height - baseline - 6)
        label_bottom = min(height - 1, label_top + text_height + baseline + 6)
        label_right = min(width - 1, x1 + text_width + 8)
        cv2.rectangle(annotated, (x1, label_top), (label_right, label_bottom), color, -1)
        text_y = min(height - 1, label_top + text_height + 2)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return annotated
