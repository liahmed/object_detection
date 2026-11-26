from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
BASE_MODEL_PATH = PROJECT_ROOT / "models" / "yolov8n.pt"
TRAINED_MODEL_PATH = PROJECT_ROOT / "runs" / "car_object_detection" / "weights" / "best.pt"
MODEL_PATH = TRAINED_MODEL_PATH if TRAINED_MODEL_PATH.is_file() else BASE_MODEL_PATH
INPUT_DIR = PROJECT_ROOT / "input"
OUTPUT_DIR = PROJECT_ROOT / "output"
CONFIDENCE_THRESHOLD = 0.5
SUPPORTED_MODES = ("webcam", "image", "video")
