"""
Lazy model loader for Celery workers.
Loads CLIP, YOLOv8, EasyOCR, Whisper, and EfficientNet models once per
worker process and caches them in a module-level dict.
"""
import torch
import torch.nn as nn
import open_clip
from ultralytics import YOLO
import easyocr
from torchvision import models as tv_models, transforms
from faster_whisper import WhisperModel
from loguru import logger
from tasks.device_utils import get_torch_device, has_cuda

_models = {}


def get_models() -> dict:
    """
    Return cached ML models, loading them on first call.

    Returns a dict with keys:
        clip_model, clip_preprocess, yolo, ocr, whisper,
        efficientnet, efficientnet_preprocess, device
    """
    if not _models:
        device = get_torch_device()
        yolo_device = 0 if device == "cuda" else "cpu"
        logger.info(f"Loading ML models on device '{device}' ...")

        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32-quickgelu", pretrained="openai", device=device
        )
        model.eval()
        _models["clip_model"] = model
        _models["clip_preprocess"] = preprocess
        logger.success("CLIP model loaded.")

        _models["yolo"] = YOLO("yolov8n.pt")
        _models["yolo_device"] = yolo_device
        logger.success("YOLOv8 model loaded.")

        _models["ocr"] = easyocr.Reader(["en"], gpu=has_cuda())
        logger.success("EasyOCR model loaded.")

        whisper_compute = "float16" if device == "cuda" else "int8"
        _models["whisper"] = WhisperModel("small", device=device, compute_type=whisper_compute)
        logger.success("Whisper model loaded.")

        # EfficientNet-B0 for duplicate detection embeddings (1280-dim)
        efficientnet = tv_models.efficientnet_b0(
            weights=tv_models.EfficientNet_B0_Weights.DEFAULT
        )
        efficientnet.classifier = nn.Identity()  # Strip classification head
        efficientnet = efficientnet.to(device)
        efficientnet.eval()
        _models["efficientnet"] = efficientnet
        _models["efficientnet_preprocess"] = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        logger.success("EfficientNet-B0 model loaded.")

        _models["device"] = device
        logger.success("All ML models ready.")

    return _models

