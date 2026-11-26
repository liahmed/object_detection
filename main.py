import argparse
from pathlib import Path

from config import CONFIDENCE_THRESHOLD, MODEL_PATH, SUPPORTED_MODES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-time YOLOv8 object detection for webcam, image, and video."
    )
    parser.add_argument(
        "--mode",
        choices=SUPPORTED_MODES,
        required=True,
        help="Detection mode.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Path to an image or video (required for image and video modes).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help=f"Minimum detection confidence (default: {CONFIDENCE_THRESHOLD}).",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help=(
            "Model weights file. For example, models\\yolov8n.pt forces the "
            "pretrained COCO model instead of the automatically selected checkpoint."
        ),
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save annotated images/videos to the output directory.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Do not open an OpenCV preview window for image or video mode.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.mode in ("image", "video") and args.input is None:
        parser.error(f"--input is required when --mode is {args.mode}.")
    if args.mode == "webcam" and args.input is not None:
        parser.error("--input is only valid for image and video modes.")
    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1.")

    from src.detector import ObjectDetector

    detector = ObjectDetector(
        model_path=args.weights or MODEL_PATH,
        confidence_threshold=args.confidence,
    )
    if args.mode == "webcam":
        from src.webcam_processor import process_webcam

        process_webcam(detector, camera_index=args.camera_index, save=args.save)
    elif args.mode == "image":
        from src.image_processor import process_image

        process_image(
            detector,
            args.input,
            save=args.save,
            display=not args.no_display,
        )
    else:
        from src.video_processor import process_video

        process_video(
            detector,
            args.input,
            save=args.save,
            display=not args.no_display,
        )


if __name__ == "__main__":
    main()
