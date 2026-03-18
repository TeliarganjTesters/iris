"""
Celery task for background image ML processing.
Runs CLIP, YOLOv8, and EasyOCR on an uploaded image and writes results to DB.
"""
import io
import uuid

import numpy as np
import torch
from PIL import Image as PILImage
from loguru import logger
from sqlalchemy import select

from celery_app import celery
from database import SyncSession
from models import Image, ImageEmbedding, DetectedObject, ExtractedText
from tasks.ml_models import get_models
from tasks.sync_storage import get_media_bytes


@celery.task(bind=True, max_retries=3, default_retry_delay=30)
def process_image(self, image_id: str):
    """
    Run the full ML pipeline on a stored image.

    1. Load image bytes from DB
    2. Run CLIP → save ImageEmbedding
    3. Run YOLOv8 → save DetectedObject records
    4. Run EasyOCR → save ExtractedText records
    5. Update processing_status to 'completed' (or 'failed')
    """
    logger.info(f"[Task] Starting image processing: {image_id}")
    db = SyncSession()

    try:
        # ── Load image record ──────────────────────────────────
        image_uuid = uuid.UUID(image_id)
        result = db.execute(select(Image).where(Image.id == image_uuid))
        image_record = result.scalar_one_or_none()

        if image_record is None:
            logger.error(f"[Task] Image not found: {image_id}")
            return

        # Mark as processing
        image_record.processing_status = "processing"
        db.commit()

        # Load raw bytes
        identifier = image_record.storage_url or str(image_record.media_file_id)
        media_result = get_media_bytes(db, identifier)
        if media_result is None:
            raise ValueError(f"Media file not found for image {image_id}")

        content, _ = media_result
        pil_image = PILImage.open(io.BytesIO(content)).convert("RGB")

        # ── Get ML models ──────────────────────────────────────
        models = get_models()
        clip_model = models["clip_model"]
        preprocess = models["clip_preprocess"]
        device = models["device"]
        yolo_model = models["yolo"]
        yolo_device = models["yolo_device"]
        ocr_reader = models["ocr"]

        # ── 1. CLIP Embedding ──────────────────────────────────
        try:
            image_tensor = preprocess(pil_image).unsqueeze(0).to(device)
            with torch.no_grad():
                image_features = clip_model.encode_image(image_tensor)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            embedding_list = image_features.squeeze().cpu().numpy().tolist()

            embedding_record = ImageEmbedding(
                image_id=image_record.id,
                embedding=embedding_list,
                model_name="ViT-B/32",
            )
            db.add(embedding_record)
            db.commit()
            logger.success(f"[Task] CLIP embedding saved for {image_id}")
        except Exception as e:
            logger.warning(f"[Task] CLIP failed for {image_id}: {e}")

        # ── 2. YOLOv8 Object Detection ────────────────────────
        detected_count = 0
        try:
            results = yolo_model(pil_image, verbose=False, device=yolo_device)
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for i in range(len(boxes)):
                        box = boxes.xyxyn[i].cpu().numpy()
                        x1, y1, x2, y2 = box

                        class_id = int(boxes.cls[i].cpu().numpy())
                        confidence = float(boxes.conf[i].cpu().numpy())
                        class_name = result.names[class_id]

                        detected_obj = DetectedObject(
                            image_id=image_record.id,
                            class_name=class_name,
                            class_id=class_id,
                            confidence=confidence,
                            bbox_x=float(x1),
                            bbox_y=float(y1),
                            bbox_width=float(x2 - x1),
                            bbox_height=float(y2 - y1),
                        )
                        db.add(detected_obj)
                        detected_count += 1

            db.commit()
            logger.success(f"[Task] YOLOv8 detected {detected_count} objects in {image_id}")
        except Exception as e:
            logger.warning(f"[Task] YOLOv8 failed for {image_id}: {e}")

        # ── 3. EasyOCR Text Extraction ─────────────────────────
        text_count = 0
        try:
            img_width, img_height = pil_image.size
            img_array = np.array(pil_image)
            ocr_results = ocr_reader.readtext(img_array)

            for (bbox, text, confidence) in ocr_results:
                x1, y1 = bbox[0]
                x2, y2 = bbox[2]

                extracted_text = ExtractedText(
                    image_id=image_record.id,
                    text=text,
                    confidence=float(confidence),
                    bbox_x=float(x1) / img_width,
                    bbox_y=float(y1) / img_height,
                    bbox_width=float(x2 - x1) / img_width,
                    bbox_height=float(y2 - y1) / img_height,
                )
                db.add(extracted_text)
                text_count += 1

            db.commit()
            logger.success(f"[Task] EasyOCR found {text_count} text regions in {image_id}")
        except Exception as e:
            logger.warning(f"[Task] EasyOCR failed for {image_id}: {e}")

        # ── Mark completed ─────────────────────────────────────
        image_record.processing_status = "completed"
        db.commit()
        logger.success(
            f"[Task] Image processing completed: {image_id} "
            f"(objects={detected_count}, texts={text_count})"
        )

    except Exception as exc:
        db.rollback()
        # Mark as failed
        try:
            result = db.execute(select(Image).where(Image.id == uuid.UUID(image_id)))
            rec = result.scalar_one_or_none()
            if rec:
                rec.processing_status = "failed"
                db.commit()
        except Exception:
            pass

        logger.error(f"[Task] Image processing failed: {image_id} — {exc}")
        raise self.retry(exc=exc)

    finally:
        db.close()
