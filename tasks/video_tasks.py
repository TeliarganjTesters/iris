"""
Celery task for background video ML processing.
Extracts frames, deduplicates using histogram-based shot segmentation,
and runs CLIP, YOLOv8, and EasyOCR on unique frames only.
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
    VideoTranscript, VideoExif
)
from tasks.ml_models import get_models
from tasks.sync_storage import get_media_bytes, sync_save_bytes
from tasks.shot_segmentation import compute_histogram, is_duplicate

# Must match the constant in main.py
FRAME_EXTRACTION_INTERVAL = 1.0  # 1 frame per second

# Shot segmentation: frames with histogram similarity >= this are skipped
DEDUP_THRESHOLD = 0.95


@celery.task(bind=True, max_retries=2, default_retry_delay=60)
def process_video(self, video_id: str):
    """
    Run the full ML pipeline on a stored video.

    1. Load video bytes, write to temp file
    2. Extract frames at FRAME_EXTRACTION_INTERVAL
    3. Deduplicate frames using HSV histogram comparison
    4. For each unique frame: CLIP + YOLOv8 + EasyOCR → save records
    5. Update processing_status to 'completed' (or 'failed')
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

        # ── EXIF / Metadata Extraction ─────────────────────────
        try:
            import av
            from datetime import datetime
            import re
            
            def _sanitize(v):
                if isinstance(v, str): return v.replace('\x00', '').strip()
                if isinstance(v, list): return [_sanitize(i) for i in v]
                if isinstance(v, tuple): return tuple(_sanitize(i) for i in v)
                if isinstance(v, dict): return {k: _sanitize(val) for k, val in v.items()}
                return v
            
            container = av.open(tmp_path)
            meta_dict = dict(container.metadata) if container.metadata else {}
            
            video_stream = next((s for s in container.streams if s.type == 'video'), None)
            if video_stream and video_stream.metadata:
                meta_dict.update(dict(video_stream.metadata))
                
            make = meta_dict.get('make')
            model = meta_dict.get('model')
            
            creation_time_str = meta_dict.get('creation_time')
            creation_time = None
            if creation_time_str:
                try:
                    # e.g., '2023-01-01T10:00:00Z' or '2023-01-01 10:00:00'
                    creation_time_str_clean = creation_time_str.replace('Z', '+00:00')
                    creation_time = datetime.fromisoformat(creation_time_str_clean)
                except ValueError:
                    try:
                         creation_time = datetime.strptime(creation_time_str[0:19], "%Y-%m-%d %H:%M:%S")
                    except ValueError:
                         pass
            
            location = meta_dict.get('location')
            gps_lat, gps_lon = None, None
            if location:
                # ISO 6709 standard parsing: Lat, Lon, optional Altitude, trailing slash
                match = re.search(r'^([+-]\d+\.?\d*)([+-]\d+\.?\d*)([+-]\d+\.?\d*)?\/$', location.strip())
                if match:
                    try:
                        gps_lat = float(match.group(1))  # Latitude is always first
                        gps_lon = float(match.group(2))  # Longitude is always second
                    except ValueError:
                        pass
                        
            # Apply sanitizer to meta_dict
            meta_dict = _sanitize(meta_dict)
            make = _sanitize(make)
            model = _sanitize(model)
            
            video_exif = VideoExif(
                video_id=video_record.id,
                make=make,
                model=model,
                creation_time=creation_time,
                gps_latitude=gps_lat,
                gps_longitude=gps_lon,
                raw_data=meta_dict
            )
            db.add(video_exif)
            db.commit()
            logger.info(f"[Task] Metadata saved for video {video_id}")
            container.close()
        except Exception as e:
            logger.warning(f"[Task] Video metadata extraction failed for {video_id}: {e}")

        # ── Thumbnail Generation ───────────────────────────────
        try:
            logger.info(f"[Task] Generating thumbnail for {video_id}")
            cap_thumb = cv2.VideoCapture(tmp_path)
            if cap_thumb.isOpened():
                # Seek to 1 second
                cap_thumb.set(cv2.CAP_PROP_POS_MSEC, 1000)
                ret, frame = cap_thumb.read()
                if not ret:
                    # Fallback to start if video is shorter than 1s
                    cap_thumb.set(cv2.CAP_PROP_POS_MSEC, 0)
                    ret, frame = cap_thumb.read()
                
                if ret:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_image_thumb = PILImage.fromarray(frame_rgb)
                    
                    thumb_width = 400
                    orig_w, orig_h = pil_image_thumb.size
                    if orig_w > thumb_width:
                        thumb_height = int((thumb_width / orig_w) * orig_h)
                    else:
                        thumb_width, thumb_height = orig_w, orig_h

                    thumb_img = pil_image_thumb.resize((thumb_width, thumb_height), PILImage.Resampling.LANCZOS)
                    
                    thumb_io = io.BytesIO()
                    thumb_img.save(thumb_io, format="JPEG", quality=85)
                    thumb_bytes = thumb_io.getvalue()
                    
                    thumb_key = sync_save_bytes(thumb_bytes, "image/jpeg", f"thumbnail_{video_id}.jpg")
                    video_record.thumbnail_url = thumb_key
                    db.commit()
                    logger.success(f"[Task] Thumbnail generated and uploaded for {video_id}")
                else:
                    logger.warning(f"[Task] Could not read any frame for thumbnail of {video_id}")
                cap_thumb.release()
        except Exception as e:
            logger.warning(f"[Task] Thumbnail generation failed for {video_id}: {e}")

        # ── Get ML models ──────────────────────────────────────
        models = get_models()
        clip_model = models["clip_model"]
        preprocess = models["clip_preprocess"]
        device = models["device"]
        yolo_model = models["yolo"]
        yolo_device = models["yolo_device"]
        ocr_reader = models["ocr"]
        whisper_model = models["whisper"]

        # ── Transcribe video ───────────────────────────────────
        try:
            logger.info(f"[Task] Running Faster-Whisper on {video_id}")
            segments, _ = whisper_model.transcribe(tmp_path, vad_filter=True)
            for segment in segments:
                transcript_record = VideoTranscript(
                    video_id=video_record.id,
                    start_time=float(segment.start),
                    end_time=float(segment.end),
                    text=segment.text
                )
                db.add(transcript_record)
            db.commit()
            logger.success(f"[Task] Transcription completed for {video_id}")
        except Exception as e:
            logger.warning(f"[Task] Whisper transcription failed for {video_id}: {e}")

        # ── Extract video metadata ─────────────────────────────
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise ValueError("Could not open video file")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Persist video dimensions to the record
        video_record.width = width
        video_record.height = height
        video_record.fps = fps

        frames_to_skip = max(1, int(fps * FRAME_EXTRACTION_INTERVAL)) if fps > 0 else 1

        extracted_frame_count = 0  # Unique frames kept after dedup
        total_sampled = 0          # Total frames sampled (before dedup)
        total_objects = 0
        total_texts = 0
        frame_number = 0

        # Shot segmentation state
        prev_hist = None
        prev_frame_record = None  # Reference to the last kept frame record
        represented_count = 0  # How many sampled frames the current segment covers

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_number % frames_to_skip == 0:
                total_sampled += 1
                timestamp_seconds = frame_number / fps if fps > 0 else 0

                # ── Shot segmentation: histogram dedup ─────────
                current_hist = compute_histogram(frame)

                if prev_hist is not None:
                    dup, similarity = is_duplicate(prev_hist, current_hist, DEDUP_THRESHOLD)
                    if dup:
                        # Duplicate frame — skip ML processing, just count it
                        represented_count += 1
                        frame_number += 1
                        continue

                # This frame is unique (or the first frame).
                # Update the previous kept frame's count with accumulated duplicates.
                if prev_frame_record is not None and represented_count > 1:
                    prev_frame_record.frames_represented = represented_count

                represented_count = 1
                prev_hist = current_hist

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

                # Create frame record with frames_represented
                frame_record = VideoFrame(
                    video_id=video_record.id,
                    frame_number=extracted_frame_count,
                    timestamp_seconds=timestamp_seconds,
                    storage_key=frame_storage_key,
                    width=width,
                    height=height,
                    frames_represented=represented_count,
                )
                db.add(frame_record)
                db.flush()  # Get frame ID
                prev_frame_record = frame_record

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
                    logger.info(f"[Task] Processed {extracted_frame_count} unique frames for {video_id}")

            frame_number += 1

        cap.release()

        # Update the last kept frame's represented count to include
        # any trailing duplicate frames at the end of the video
        if prev_frame_record is not None and represented_count > 1:
            prev_frame_record.frames_represented = represented_count

        # ── Final update ───────────────────────────────────────
        video_record.frame_count = extracted_frame_count
        video_record.total_sampled_frames = total_sampled
        video_record.processed_frames = extracted_frame_count
        video_record.processing_status = "completed"
        db.commit()

        dedup_removed = total_sampled - extracted_frame_count
        logger.success(
            f"[Task] Video processing completed: {video_id} — "
            f"sampled {total_sampled} frames, kept {extracted_frame_count} unique "
            f"(removed {dedup_removed} duplicates), "
            f"{total_objects} objects, {total_texts} texts"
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
