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
