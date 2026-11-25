from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
from tqdm import tqdm

from config import OUTPUT_DIR
from src.annotator import annotate_frame
from src.detector import ObjectDetector
from src.reporting import DetectionSummary


def process_video(
    detector: ObjectDetector,
    input_path: Path,
    save: bool = False,
    display: bool = True,
) -> Path | None:
    if not input_path.is_file():
        raise FileNotFoundError(f"Video file not found: {input_path}")

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not open video: {input_path}")

    writer: cv2.VideoWriter | None = None
    output_path: Path | None = None
    summary = DetectionSummary()
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    processed_frames = 0
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    try:
        if save:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            output_path = OUTPUT_DIR / f"{input_path.stem}_annotated_{timestamp}.mp4"

        with tqdm(
            total=frame_count if frame_count > 0 else None,
            desc="Processing video",
            unit="frame",
        ) as progress:
            while True:
                success, frame = capture.read()
                if not success:
                    break

                detections = detector.run_inference(frame)
                summary.add(detections)
                annotated = annotate_frame(frame, detections)

                if save and writer is None:
                    height, width = annotated.shape[:2]
                    writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not create output video: {output_path}")

                if writer is not None:
                    writer.write(annotated)

                processed_frames += 1
                progress.update(1)

                if display:
                    cv2.imshow("YOLOv8 Object Detection", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    if processed_frames == 0:
        raise ValueError(f"No readable frames found in video: {input_path}")

    summary.print(title=f"Video Summary: {input_path.name}")
    if output_path is not None:
        print(f"Saved annotated video: {output_path}")
    return output_path
