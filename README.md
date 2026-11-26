# YOLOv8 Object Detection

A Python 3.10+ application for detecting objects in images, video files, and a
live webcam feed. It uses Ultralytics YOLOv8, OpenCV, and PyTorch. The
`yolov8n.pt` model is downloaded by Ultralytics on first run and stored under
`models/`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Put image and video inputs in `input/` or provide paths from elsewhere. By
default, annotated output is previewed but not saved. Add `--save` to write the
annotated result to `output/`. Use `--no-display` to process without opening a
preview window (image and video modes).

## Run

### Webcam

```powershell
python main.py --mode webcam
```

Press **Q** to quit or **S** to save a snapshot in `output/`. Add `--save` to
also record the annotated webcam stream as portrait 1080×1920 (9:16) at
30 FPS:

```powershell
python main.py --mode webcam --camera-index 0 --confidence 0.5 --save
```

The webcam requests a 1080×1920, 30 FPS capture mode. Each captured frame is
center-cropped to 9:16 and resized to 1080×1920, so landscape cameras keep the
center of the scene and the preview, snapshots, and saved video all use the
same portrait framing. Actual live inference speed depends on camera and
hardware performance; saved video is encoded at 30 FPS.

### Image

```powershell
python main.py --mode image --input input\street.jpg --save
python main.py --mode image --input input\images.jpg --weights models\yolov8n.pt --confidence 0.25 --save
```

### Video

```powershell
python main.py --mode video --input input\traffic.mp4 --confidence 0.5 --save
```

Video processing shows a `tqdm` frame progress bar. All modes print a Rich
summary with the detection count and average confidence per class.

## Example output

```text
                 Image Summary: street.jpg
┏━━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━━━━━┓
┃ Class  ┃ Count ┃ Avg Confidence ┃
┡━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━━━━━┩
│ person │     3 │          91.2% │
│ car    │     1 │          88.5% │
└────────┴───────┴────────────────┘
Saved annotated image: output\street_annotated_20260115_142530.jpg
```

The confidence threshold defaults to `0.5` and can be overridden from
`0.0` to `1.0` with `--confidence`. Class colors are generated consistently
from each model class index.

By default, the application uses the trained car checkpoint when it exists,
otherwise it uses `models/yolov8n.pt`. To explicitly use the original pretrained
YOLOv8n model, pass its weights path:

```powershell
python main.py --mode image --input input\images.jpg --weights models\yolov8n.pt --confidence 0.25 --save
```

The same `--weights models\yolov8n.pt` option works with webcam and video modes.

## Train on the Kaggle car dataset

The training workflow uses
[Kaggle's car-object-detection dataset](https://www.kaggle.com/datasets/sshikamaru/car-object-detection).
`train.py` downloads it with KaggleHub, converts its bounding-box CSV into
YOLO labels, and splits the labeled training images into train and validation
sets by temporal blocks. This reduces leakage between neighboring video
frames. Images without boxes are retained as negative examples.

Prepare the dataset without training:

```powershell
python train.py --prepare-only
```

Train YOLOv8n and evaluate the best checkpoint on the labeled validation set:

```powershell
python train.py --epochs 50 --imgsz 640 --batch 16
```

To select a GPU explicitly, for example:

```powershell
python train.py --epochs 50 --imgsz 640 --batch 16 --device 0
```

Training `results.csv` and graphs are written to `runs/car_object_detection/`;
the final validation metrics and plots, including confusion matrices and
precision/recall curves, are written to
`runs/car_object_detection_validation/`. The trained checkpoint is
`runs/car_object_detection/weights/best.pt`.
Once that file exists, the regular image, video, and webcam commands
automatically use it instead of the original YOLOv8n weights. `train.py` always
starts training from the original YOLOv8n weights.

The dataset's Kaggle `testing_images` split has no ground-truth labels, so it
cannot produce precision, recall, mAP, or a confusion matrix. The workflow
therefore reports metrics on a held-out validation split from the labeled
training data, not on Kaggle's unlabeled test images. The generated dataset,
training runs, and downloaded data are excluded from Git.
