from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
MODEL_ROOT = ROOT / "models"
WEB_DIR = ROOT / "web"

DEFAULT_DATASET = "100acc"
DEFAULT_MODEL = "MBTN"
MAX_BATCH = 4


def model_dir(model_id: str) -> Path:
    return MODEL_ROOT / model_id


def onnx_path(model_id: str) -> Path:
    return model_dir(model_id) / "model.onnx"


def manifest_path(model_id: str) -> Path:
    return model_dir(model_id) / "model.json"
