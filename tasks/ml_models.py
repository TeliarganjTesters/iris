"""
Lazy model loader for Celery workers.
Loads CLIP, YOLOv8, EasyOCR, and FaceNet models once per worker process
and caches them in a module-level dict.
"""
import torch
import clip
from ultralytics import YOLO
import easyocr
from faster_whisper import WhisperModel
from facenet_pytorch import MTCNN, InceptionResnetV1
from loguru import logger
from tasks.device_utils import get_torch_device, has_cuda

_models = {}


def get_models() -> dict:
    """
    Return cached ML models, loading them on first call.

    Returns a dict with keys:
        clip_model, clip_preprocess, yolo, ocr, device
    """
    if not _models:
        device = get_torch_device()
        yolo_device = 0 if device == "cuda" else "cpu"
        logger.info(f"Loading ML models on device '{device}' ...")

        model, preprocess = clip.load("ViT-B/32", device=device)
        _models["clip_model"] = model
        _models["clip_preprocess"] = preprocess
        logger.success("CLIP model loaded.")

        _models["yolo"] = YOLO("yolov8n.pt")
        _models["yolo_device"] = yolo_device
        logger.success("YOLOv8 model loaded.")

        _models["ocr"] = easyocr.Reader(["en"], gpu=has_cuda())
        logger.success("EasyOCR model loaded.")

        # whisper_compute = "float16" if device == "cuda" else "int8"
        # _models["whisper"] = WhisperModel("large-v3-turbo", device=device, compute_type=whisper_compute)
        # logger.success("Whisper model loaded.")

        # FaceNet: MTCNN for face detection, InceptionResnetV1 for embeddings
        _models["mtcnn"] = MTCNN(
            keep_all=True,
            min_face_size=50,
            device=device,
            post_process=False,
        )
        _models["facenet"] = InceptionResnetV1(
            pretrained="vggface2"
        ).eval().to(device)
        logger.success("FaceNet (MTCNN + InceptionResnetV1) loaded.")

        _models["device"] = device
        logger.success("All ML models ready.")

    return _models
