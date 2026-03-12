"""
Lazy model loader for Celery workers.
Loads CLIP, YOLOv8, and EasyOCR models once per worker process
and caches them in a module-level dict.
"""
import torch
import clip
from ultralytics import YOLO
import easyocr
from loguru import logger

_models = {}


def get_models() -> dict:
    """
    Return cached ML models, loading them on first call.

    Returns a dict with keys:
        clip_model, clip_preprocess, yolo, ocr, device
    """
    if not _models:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading ML models on device '{device}' ...")

        model, preprocess = clip.load("ViT-B/32", device=device)
        _models["clip_model"] = model
        _models["clip_preprocess"] = preprocess
        logger.success("CLIP model loaded.")

        _models["yolo"] = YOLO("yolov8n.pt")
        logger.success("YOLOv8 model loaded.")

        _models["ocr"] = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
        logger.success("EasyOCR model loaded.")

        _models["device"] = device
        logger.success("All ML models ready.")

    return _models
