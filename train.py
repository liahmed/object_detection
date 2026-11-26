import argparse
import csv
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml
from PIL import Image
from tqdm import tqdm

from config import BASE_MODEL_PATH, PROJECT_ROOT

KAGGLE_DATASET_HANDLE = "sshikamaru/car-object-detection"
DEFAULT_DATASET_DIR = PROJECT_ROOT / "datasets" / "car-object-detection-yolo"
RUNS_DIR = PROJECT_ROOT / "runs"
GENERATED_MARKER = ".generated_by_train_py"
TEMPORAL_BLOCKS = 20


def _find_dataset_root(dataset_path: Path) -> Path:
    candidates = (dataset_path, dataset_path / "data")
    for candidate in candidates:
        if (candidate / "training_images").is_dir():
            return candidate

    raise FileNotFoundError(
        "Could not find a training_images folder in "
        f"{dataset_path}. Pass the KaggleHub dataset path or its data folder."
    )


def _load_annotations(
    dataset_root: Path,
) -> dict[str, list[tuple[float, float, float, float]]]:
    csv_files = sorted(dataset_root.glob("train_solution_bounding_boxes*.csv"))
    if len(csv_files) != 1:
        raise FileNotFoundError(
            "Expected exactly one train_solution_bounding_boxes*.csv file in "
            f"{dataset_root}; found {len(csv_files)}."
        )

    annotations: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    with csv_files[0].open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"image", "xmin", "ymin", "xmax", "ymax"}
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Annotation CSV must include columns: {', '.join(sorted(required_columns))}."
            )

        for line_number, row in enumerate(reader, start=2):
            image_name = row["image"].strip()
            try:
                box = tuple(float(row[key]) for key in ("xmin", "ymin", "xmax", "ymax"))
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid bounding box at {csv_files[0]}:{line_number}."
                ) from error
            if not all(math.isfinite(value) for value in box):
                raise ValueError(f"Non-finite bounding box at {csv_files[0]}:{line_number}.")
            annotations[image_name].append(box)

    return annotations


def _split_by_temporal_blocks(
    images: list[Path],
    annotations: dict[str, list[tuple[float, float, float, float]]],
    val_fraction: float,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    if len(images) < 2:
        raise ValueError("At least two training images are required.")

    def frame_number(path: Path) -> tuple[int, str]:
        try:
            return int(path.stem.rsplit("_", 1)[1]), path.name
        except (IndexError, ValueError):
            return 0, path.name

    ordered_images = sorted(images, key=frame_number)
    block_count = min(TEMPORAL_BLOCKS, len(ordered_images))
    block_size = math.ceil(len(ordered_images) / block_count)
    blocks = [
        ordered_images[index : index + block_size]
        for index in range(0, len(ordered_images), block_size)
    ]
    val_block_count = min(len(blocks) - 1, max(1, round(len(blocks) * val_fraction)))
    block_indices = list(range(len(blocks)))
    random.Random(seed).shuffle(block_indices)
    val_indices = set(block_indices[:val_block_count])

    positive_blocks = {
        index
        for index, block in enumerate(blocks)
        if any(annotations.get(image.name) for image in block)
    }
    if not positive_blocks:
        raise ValueError("The labeled dataset contains no bounding boxes.")

    if not (val_indices & positive_blocks):
        val_indices.remove(min(val_indices))
        val_indices.add(min(positive_blocks - val_indices))

    if positive_blocks.issubset(val_indices):
        negative_train_blocks = set(range(len(blocks))) - val_indices - positive_blocks
        if not negative_train_blocks:
            raise ValueError("Unable to create train and validation splits with labeled images.")
        val_indices.remove(min(val_indices & positive_blocks))
        val_indices.add(min(negative_train_blocks))

    train_images = [
        image for index, block in enumerate(blocks) if index not in val_indices for image in block
    ]
    val_images = [image for index in sorted(val_indices) for image in blocks[index]]
    return train_images, val_images


def _write_yolo_label(
    image_path: Path,
    output_path: Path,
    boxes: list[tuple[float, float, float, float]],
) -> None:
    with Image.open(image_path) as image:
        width, height = image.size

    lines: list[str] = []
    for xmin, ymin, xmax, ymax in boxes:
        xmin = min(max(xmin, 0.0), float(width))
        xmax = min(max(xmax, 0.0), float(width))
        ymin = min(max(ymin, 0.0), float(height))
        ymax = min(max(ymax, 0.0), float(height))
        if xmax <= xmin or ymax <= ymin:
            raise ValueError(
                f"Invalid bounding box for {image_path.name}: "
                f"{xmin, ymin, xmax, ymax}"
            )

        center_x = ((xmin + xmax) / 2.0) / width
        center_y = ((ymin + ymax) / 2.0) / height
        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height
        lines.append(
            f"0 {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}"
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def prepare_dataset(
    dataset_path: Path,
    output_dir: Path = DEFAULT_DATASET_DIR,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[Path, dict[str, int]]:
    if not 0.1 <= val_fraction <= 0.5:
        raise ValueError("Validation fraction must be between 0.1 and 0.5.")

    dataset_root = _find_dataset_root(dataset_path)
    images_dir = dataset_root / "training_images"
    images = sorted(images_dir.glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"No .jpg training images found in {images_dir}.")

    annotations = _load_annotations(dataset_root)
    image_names = {image.name for image in images}
    missing_images = sorted(set(annotations) - image_names)
    if missing_images:
        raise ValueError(
            "Annotation CSV references missing images, for example: "
            + ", ".join(missing_images[:5])
        )

    train_images, val_images = _split_by_temporal_blocks(
        images, annotations, val_fraction, seed
    )
    if output_dir.exists() and not (output_dir / GENERATED_MARKER).is_file():
        raise FileExistsError(
            f"{output_dir} already exists and is not marked as generated by this script. "
            "Choose another --output-dir to avoid overwriting user files."
        )
    if (output_dir / GENERATED_MARKER).is_file():
        shutil.rmtree(output_dir)

    for split_name, split_images in (("train", train_images), ("val", val_images)):
        target_images = output_dir / "images" / split_name
        target_labels = output_dir / "labels" / split_name
        target_images.mkdir(parents=True, exist_ok=True)
        target_labels.mkdir(parents=True, exist_ok=True)

        for source_image in tqdm(
            split_images, desc=f"Preparing {split_name}", unit="image"
        ):
            shutil.copy2(source_image, target_images / source_image.name)
            _write_yolo_label(
                source_image,
                target_labels / f"{source_image.stem}.txt",
                annotations.get(source_image.name, []),
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / GENERATED_MARKER).write_text(
        "Generated by train.py. Safe to replace on a later preparation run.\n",
        encoding="utf-8",
    )
    yaml_path = output_dir / "dataset.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": str(output_dir.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": ["car"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    counts = {
        "training_images": len(train_images),
        "validation_images": len(val_images),
        "labeled_boxes": sum(len(boxes) for boxes in annotations.values()),
    }
    return yaml_path, counts


def _download_dataset() -> Path:
    try:
        import kagglehub
    except ImportError as error:
        raise RuntimeError(
            "KaggleHub is required. Install project dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from error

    print(f"Downloading Kaggle dataset: {KAGGLE_DATASET_HANDLE}")
    return Path(kagglehub.dataset_download(KAGGLE_DATASET_HANDLE))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare and train YOLOv8 on Kaggle's car-object-detection dataset."
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        help="Existing KaggleHub download path; downloads the dataset when omitted.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help=f"Generated YOLO dataset directory (default: {DEFAULT_DATASET_DIR}).",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50).")
    parser.add_argument(
        "--imgsz", type=int, default=640, help="Training image size (default: 640)."
    )
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16).")
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="Fraction of temporal blocks reserved for validation (default: 0.2).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Split and training seed.")
    parser.add_argument(
        "--device",
        help="Training device such as 0 or cpu; auto-selected if omitted.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Download and convert the dataset but do not train or evaluate.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")
    if args.imgsz < 1 or args.batch < 1:
        parser.error("--imgsz and --batch must be positive integers.")
    if not 0.1 <= args.val_fraction <= 0.5:
        parser.error("--val-fraction must be between 0.1 and 0.5.")

    downloaded_path = args.dataset_path or _download_dataset()
    yaml_path, counts = prepare_dataset(
        downloaded_path,
        output_dir=args.output_dir,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    print(
        "Prepared YOLO dataset: "
        f"{counts['training_images']} train images, "
        f"{counts['validation_images']} validation images, "
        f"{counts['labeled_boxes']} car boxes."
    )
    print(f"Dataset config: {yaml_path}")

    if args.prepare_only:
        print("Preparation complete; training was skipped.")
        return

    from ultralytics import YOLO

    model = YOLO(str(BASE_MODEL_PATH))
    train_options: dict[str, Any] = {
        "data": str(yaml_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
        "plots": True,
        "project": str(RUNS_DIR),
        "name": "car_object_detection",
        "exist_ok": True,
    }
    if args.device:
        train_options["device"] = args.device

    print("Training YOLOv8; Ultralytics will save training metrics and plots under runs/.")
    model.train(**train_options)

    best_weights = RUNS_DIR / "car_object_detection" / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Training finished but best weights were not found: {best_weights}")

    print(f"Evaluating best weights on the labeled validation split: {best_weights}")
    evaluation_model = YOLO(str(best_weights))
    metrics = evaluation_model.val(
        data=str(yaml_path),
        split="val",
        plots=True,
        project=str(RUNS_DIR),
        name="car_object_detection_validation",
        exist_ok=True,
    )
    print("Validation metrics:")
    print(f"  Precision:    {metrics.box.mp:.4f}")
    print(f"  Recall:       {metrics.box.mr:.4f}")
    print(f"  mAP@0.50:     {metrics.box.map50:.4f}")
    print(f"  mAP@0.50:0.95:{metrics.box.map:.4f}")
    print(f"Training charts and CSV: {RUNS_DIR / 'car_object_detection'}")
    print(
        "Validation plots and confusion matrix: "
        f"{RUNS_DIR / 'car_object_detection_validation'}"
    )
    print(
        "The Kaggle test images are unlabeled; validation metrics are reported "
        "instead of claiming test-set accuracy."
    )


if __name__ == "__main__":
    main()
