"""
Celery task for background video ML processing.
Extracts frames and runs CLIP, YOLOv8, and EasyOCR on each frame.
"""
import io
import os
import uuid
import tempfile

import cv2
import numpy as np
import torch
from PIL import Image as PILImage
from loguru import logger
from sqlalchemy import select

from celery_app import celery
from database import SyncSession
from models import (
    Video, VideoFrame, FrameEmbedding,
    FrameDetectedObject, FrameExtractedText,
)
from tasks.ml_models import get_models
from tasks.sync_storage import get_media_bytes, sync_save_bytes

# Must match the constant in main.py
FRAME_EXTRACTION_INTERVAL = 1.0  # 1 frame per second


@celery.task(bind=True, max_retries=2, default_retry_delay=60)
def process_video(self, video_id: str):
    """
    Run the full ML pipeline on a stored video.

    1. Load video bytes, write to temp file
    2. Extract frames at FRAME_EXTRACTION_INTERVAL
    3. For each frame: CLIP + YOLOv8 + EasyOCR → save records
    4. Update processing_status to 'completed' (or 'failed')
    """
    logger.info(f"[Task] Starting video processing: {video_id}")
    db = SyncSession()
    tmp_path = None

    try:
        # ── Load video record ──────────────────────────────────
        video_uuid = uuid.UUID(video_id)
        result = db.execute(select(Video).where(Video.id == video_uuid))
        video_record = result.scalar_one_or_none()

        if video_record is None:
            logger.error(f"[Task] Video not found: {video_id}")
            return

        # Mark as processing
        video_record.processing_status = "processing"
        db.commit()

        # Load raw bytes
        identifier = video_record.storage_url or str(video_record.media_file_id)
        media_result = get_media_bytes(db, identifier)
        if media_result is None:
            raise ValueError(f"Media file not found for video {video_id}")

        content, _ = media_result

        # Write to temp file for OpenCV
        file_ext = os.path.splitext(video_record.original_filename)[1] or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as tmp_file:
            tmp_file.write(content)
            tmp_path = tmp_file.name

        # ── Extract video metadata ─────────────────────────────
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise ValueError("Could not open video file")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames_to_skip = max(1, int(fps * FRAME_EXTRACTION_INTERVAL)) if fps > 0 else 1

        # ── Get ML models ──────────────────────────────────────
        models = get_models()
        clip_model = models["clip_model"]
        preprocess = models["clip_preprocess"]
        device = models["device"]
        yolo_model = models["yolo"]
        yolo_device = models["yolo_device"]
        ocr_reader = models["ocr"]

        extracted_frame_count = 0
        total_objects = 0
        total_texts = 0
        frame_number = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_number % frames_to_skip == 0:
                timestamp_seconds = frame_number / fps if fps > 0 else 0

                # Convert BGR → RGB → PIL
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = PILImage.fromarray(frame_rgb)

                # Encode frame as JPEG
                img_byte_arr = io.BytesIO()
                pil_image.save(img_byte_arr, format="JPEG", quality=85)
                frame_data = img_byte_arr.getvalue()
                
                # Upload frame to B2 storage
                frame_storage_key = sync_save_bytes(
                    content=frame_data,
                    content_type="image/jpeg",
                    original_filename=f"frame_{frame_number}.jpg"
                )

                # Create frame record
                frame_record = VideoFrame(
                    video_id=video_record.id,
                    frame_number=extracted_frame_count,
                    timestamp_seconds=timestamp_seconds,
                    storage_key=frame_storage_key,
                    width=width,
                    height=height,
                )
                db.add(frame_record)
                db.flush()  # Get frame ID

                # ── 1. CLIP Embedding ──────────────────────────
                try:
                    image_tensor = preprocess(pil_image).unsqueeze(0).to(device)
                    with torch.no_grad():
                        image_features = clip_model.encode_image(image_tensor)
                        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    embedding_list = image_features.squeeze().cpu().numpy().tolist()

                    db.add(FrameEmbedding(
                        frame_id=frame_record.id,
                        embedding=embedding_list,
                        model_name="ViT-B/32",
                    ))
                except Exception as e:
                    logger.warning(f"[Task] CLIP failed for frame {extracted_frame_count}: {e}")

                # ── 2. YOLOv8 Object Detection ─────────────────
                try:
                    yolo_results = yolo_model(pil_image, verbose=False, device=yolo_device)
                    for res in yolo_results:
                        boxes = res.boxes
                        if boxes is not None:
                            for i in range(len(boxes)):
                                box = boxes.xyxyn[i].cpu().numpy()
                                x1, y1, x2, y2 = box

                                class_id = int(boxes.cls[i].cpu().numpy())
                                confidence = float(boxes.conf[i].cpu().numpy())
                                class_name = res.names[class_id]

                                db.add(FrameDetectedObject(
                                    frame_id=frame_record.id,
                                    class_name=class_name,
                                    class_id=class_id,
                                    confidence=confidence,
                                    bbox_x=float(x1),
                                    bbox_y=float(y1),
                                    bbox_width=float(x2 - x1),
                                    bbox_height=float(y2 - y1),
                                ))
                                total_objects += 1
                except Exception as e:
                    logger.warning(f"[Task] YOLO failed for frame {extracted_frame_count}: {e}")

                # ── 3. EasyOCR Text Extraction ─────────────────
                try:
                    img_array = np.array(pil_image)
                    ocr_results = ocr_reader.readtext(img_array)

                    for (bbox, text, confidence) in ocr_results:
                        x1, y1 = bbox[0]
                        x2, y2 = bbox[2]

                        db.add(FrameExtractedText(
                            frame_id=frame_record.id,
                            text=text,
                            confidence=float(confidence),
                            bbox_x=float(x1) / width,
                            bbox_y=float(y1) / height,
                            bbox_width=float(x2 - x1) / width,
                            bbox_height=float(y2 - y1) / height,
                        ))
                        total_texts += 1
                except Exception as e:
                    logger.warning(f"[Task] OCR failed for frame {extracted_frame_count}: {e}")

                extracted_frame_count += 1

                # Commit + log progress every 10 frames
                if extracted_frame_count % 10 == 0:
                    video_record.processed_frames = extracted_frame_count
                    db.commit()
                    logger.info(f"[Task] Processed {extracted_frame_count} frames for {video_id}")

            frame_number += 1

        cap.release()

        # ── Final update ───────────────────────────────────────
        video_record.frame_count = extracted_frame_count
        video_record.processed_frames = extracted_frame_count
        video_record.processing_status = "completed"
        db.commit()

        logger.success(
            f"[Task] Video processing completed: {video_id} — "
            f"{extracted_frame_count} frames, {total_objects} objects, {total_texts} texts"
        )

    except Exception as exc:
        db.rollback()
        # Mark as failed
        try:
            result = db.execute(select(Video).where(Video.id == uuid.UUID(video_id)))
            rec = result.scalar_one_or_none()
            if rec:
                rec.processing_status = "failed"
                db.commit()
        except Exception:
            pass

        logger.error(f"[Task] Video processing failed: {video_id} — {exc}")
        raise self.retry(exc=exc)

    finally:
        db.close()
        # Clean up temp file
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
