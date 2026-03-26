"""
Celery task for background image ML processing.
Runs CLIP, YOLOv8, and EasyOCR on an uploaded image and writes results to DB.
"""
import io
import uuid

import numpy as np
import torch
from PIL import Image as PILImage, ExifTags
from loguru import logger
from sqlalchemy import select

from celery_app import celery
from database import SyncSession
from models import Image, ImageEmbedding, DetectedObject, ExtractedText, ImageExif, Face, Person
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
        pil_image_raw = PILImage.open(io.BytesIO(content))

        # ── EXIF Extraction ────────────────────────────────────
        try:
            exif_dict = pil_image_raw.getexif()
            if exif_dict:
                from datetime import datetime
                
                def _sanitize(v):
                    if isinstance(v, str): return v.replace('\x00', '').strip()
                    if isinstance(v, list): return [_sanitize(i) for i in v]
                    if isinstance(v, tuple): return tuple(_sanitize(i) for i in v)
                    if isinstance(v, dict): return {k: _sanitize(val) for k, val in v.items()}
                    return v
                
                exif_data = {}
                gps_lat = None
                gps_lon = None
                
                for tag_id, value in exif_dict.items():
                    tag_name = ExifTags.TAGS.get(tag_id, tag_id)
                    if isinstance(value, bytes):
                        try: value = value.decode('utf-8')
                        except: value = str(value)
                    elif not isinstance(value, (int, float, str, list, dict, tuple)):
                        value = str(value)
                    exif_data[tag_name] = _sanitize(value)

                gps_info = exif_dict.get_ifd(ExifTags.IFD.GPSInfo) if hasattr(exif_dict, 'get_ifd') else None
                if gps_info:
                    gps_data = {}
                    for tag_id, value in gps_info.items():
                        tag_name = ExifTags.GPSTAGS.get(tag_id, tag_id)
                        if isinstance(value, bytes):
                            try: value = value.decode('utf-8')
                            except: value = str(value)
                        elif not isinstance(value, (int, float, str, list, dict, tuple)):
                            value = str(value)
                        gps_data[tag_name] = _sanitize(value)
                    exif_data['GPSInfo'] = gps_data
                    
                    if 'GPSLatitude' in gps_data and 'GPSLongitude' in gps_data:
                        def _conv(v): return float(v[0]) + float(v[1])/60.0 + float(v[2])/3600.0
                        try:
                            lat = _conv(gps_data['GPSLatitude'])
                            if gps_data.get('GPSLatitudeRef', 'N') != 'N': lat = -lat
                            lon = _conv(gps_data['GPSLongitude'])
                            if gps_data.get('GPSLongitudeRef', 'E') != 'E': lon = -lon
                            gps_lat, gps_lon = lat, lon
                        except Exception as e:
                            logger.warning(f"GPS parse error: {e}")

                dto = exif_data.get('DateTimeOriginal')
                dto_parsed = None
                if isinstance(dto, str):
                    try: dto_parsed = datetime.strptime(dto, "%Y:%m:%d %H:%M:%S")
                    except ValueError: pass
                
                def _safe_float(val):
                    try: return float(val)
                    except: return None

                def _safe_int(val):
                    try: return int(float(val))
                    except: return None

                image_exif = ImageExif(
                    image_id=image_record.id,
                    make=str(exif_data.get('Make')) if 'Make' in exif_data else None,
                    model=str(exif_data.get('Model')) if 'Model' in exif_data else None,
                    software=str(exif_data.get('Software')) if 'Software' in exif_data else None,
                    datetime_original=dto_parsed,
                    offset_time=str(exif_data.get('OffsetTimeOriginal') or exif_data.get('OffsetTime')) if ('OffsetTimeOriginal' in exif_data or 'OffsetTime' in exif_data) else None,
                    subsec_time=str(exif_data.get('SubsecTimeOriginal') or exif_data.get('SubsecTime')) if ('SubsecTimeOriginal' in exif_data or 'SubsecTime' in exif_data) else None,
                    gps_latitude=gps_lat,
                    gps_longitude=gps_lon,
                    orientation=_safe_int(exif_data.get('Orientation')),
                    pixel_x_dimension=_safe_int(exif_data.get('ExifImageWidth') or exif_data.get('PixelXDimension')),
                    pixel_y_dimension=_safe_int(exif_data.get('ExifImageHeight') or exif_data.get('PixelYDimension')),
                    iso=_safe_int(exif_data.get('ISOSpeedRatings') or exif_data.get('PhotographicSensitivity')),
                    f_stop=_safe_float(exif_data.get('FNumber')),
                    shutter_speed=str(exif_data.get('ExposureTime')) if 'ExposureTime' in exif_data else None,
                    focal_length=_safe_float(exif_data.get('FocalLength')),
                    raw_data=exif_data
                )
                db.add(image_exif)
                db.commit()
                logger.info(f"[Task] EXIF saved for image {image_id}")
        except Exception as e:
            logger.warning(f"[Task] EXIF extraction failed for {image_id}: {e}")

        # ── Thumbnail Generation ───────────────────────────────
        try:
            thumb_width = 400
            orig_w, orig_h = pil_image_raw.size
            if orig_w > thumb_width:
                thumb_height = int((thumb_width / orig_w) * orig_h)
            else:
                thumb_width, thumb_height = orig_w, orig_h

            # Convert to sRGB if an ICC profile exists
            icc_profile = pil_image_raw.info.get('icc_profile')
            img_converted = pil_image_raw
            if icc_profile:
                try:
                    from PIL import ImageCms
                    source_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_profile))
                    srgb_profile = ImageCms.createProfile('sRGB')
                    img_converted = ImageCms.profileToProfile(pil_image_raw, source_profile, srgb_profile)
                except Exception as e:
                    logger.warning(f"[Task] ICC profile conversion failed for {image_id}: {e}")

            # Ensure RGB
            if img_converted.mode != 'RGB':
                img_converted = img_converted.convert('RGB')

            # Resize with Lanczos
            thumb_img = img_converted.resize((thumb_width, thumb_height), PILImage.Resampling.LANCZOS)

            # Save to buffer
            thumb_io = io.BytesIO()
            thumb_img.save(thumb_io, format="JPEG", quality=85)
            thumb_bytes = thumb_io.getvalue()

            from tasks.sync_storage import sync_save_bytes
            thumb_key = sync_save_bytes(thumb_bytes, "image/jpeg", f"thumbnail_{image_id}.jpg")
            
            image_record.thumbnail_url = thumb_key
            db.commit()
            logger.info(f"[Task] Thumbnail generated and uploaded for {image_id}")
        except Exception as e:
            logger.warning(f"[Task] Thumbnail generation failed for {image_id}: {e}")

        # Continue with RGB image for ML pipeline
        pil_image = pil_image_raw.convert("RGB")

        # ── Get ML models ──────────────────────────────────────
        models = get_models()
        clip_model = models["clip_model"]
        preprocess = models["clip_preprocess"]
        device = models["device"]
        yolo_model = models["yolo"]
        yolo_device = models["yolo_device"]
        ocr_reader = models["ocr"]
        mtcnn = models["mtcnn"]
        facenet = models["facenet"]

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

        # ── 4. Face Detection & Grouping (FaceNet) ─────────────
        face_count_total = 0
        FACE_MATCH_THRESHOLD = 0.65
        MIN_FACE_SIZE = 50
        try:
            img_width, img_height = pil_image.size

            # MTCNN returns aligned face crops, bounding boxes, and probs
            boxes, probs = mtcnn.detect(pil_image)

            if boxes is not None and len(boxes) > 0:
                # Get aligned face crops for embedding
                aligned_faces = mtcnn(pil_image)

                for i, (box, prob) in enumerate(zip(boxes, probs)):
                    if prob is None or prob < 0.9:
                        continue

                    x1, y1, x2, y2 = box
                    crop_w = x2 - x1
                    crop_h = y2 - y1
                    face_pixel_size = int(min(crop_w, crop_h))

                    # Quality gate: skip tiny faces
                    if face_pixel_size < MIN_FACE_SIZE:
                        logger.debug(f"[Task] Skipping tiny face {i} ({face_pixel_size}px) in {image_id}")
                        continue

                    # Compute 512-D embedding
                    face_tensor = aligned_faces[i].unsqueeze(0).to(device)
                    with torch.no_grad():
                        face_embedding = facenet(face_tensor)
                    face_embedding_np = face_embedding.squeeze().cpu().numpy()
                    face_embedding_list = face_embedding_np.tolist()

                    # Normalize bounding box to 0-1
                    norm_x = float(max(x1, 0)) / img_width
                    norm_y = float(max(y1, 0)) / img_height
                    norm_w = float(crop_w) / img_width
                    norm_h = float(crop_h) / img_height

                    # ── Centroid matching ──
                    # Find the nearest person centroid for this user
                    owner_id = image_record.user_id
                    from sqlalchemy import text as sa_text

                    nearest = db.execute(
                        sa_text(
                            "SELECT id, centroid_embedding, face_count, "
                            "       centroid_embedding <=> CAST(:emb AS vector) AS distance "
                            "FROM persons "
                            "WHERE user_id = CAST(:uid AS uuid) "
                            "ORDER BY distance ASC "
                            "LIMIT 1"
                        ),
                        {"emb": str(face_embedding_list), "uid": str(owner_id)},
                    ).fetchone()

                    assigned_person_id = None

                    if nearest is not None and nearest.distance < FACE_MATCH_THRESHOLD:
                        # Match found — update existing person centroid
                        assigned_person_id = nearest.id
                        old_count = nearest.face_count
                        old_centroid = np.array(nearest.centroid_embedding)
                        new_centroid = (
                            (old_centroid * old_count + face_embedding_np) / (old_count + 1)
                        )
                        db.execute(
                            sa_text(
                                "UPDATE persons "
                                "SET centroid_embedding = CAST(:centroid AS vector), "
                                "    face_count = :cnt, "
                                "    updated_at = NOW() "
                                "WHERE id = CAST(:pid AS uuid)"
                            ),
                            {
                                "centroid": str(new_centroid.tolist()),
                                "cnt": old_count + 1,
                                "pid": str(assigned_person_id),
                            },
                        )
                        logger.debug(
                            f"[Task] Face {i} matched to person {assigned_person_id} "
                            f"(dist={nearest.distance:.4f})"
                        )
                    else:
                        # No match — create a new person
                        new_person = Person(
                            user_id=owner_id,
                            centroid_embedding=face_embedding_list,
                            face_count=1,
                        )
                        db.add(new_person)
                        db.flush()  # get the id
                        assigned_person_id = new_person.id
                        logger.debug(
                            f"[Task] Face {i} created new person {assigned_person_id}"
                        )

                    # Save Face record
                    face_record = Face(
                        image_id=image_record.id,
                        person_id=assigned_person_id,
                        embedding=face_embedding_list,
                        bbox_x=norm_x,
                        bbox_y=norm_y,
                        bbox_width=norm_w,
                        bbox_height=norm_h,
                        confidence=float(prob),
                        face_size=face_pixel_size,
                    )
                    db.add(face_record)
                    face_count_total += 1

                db.commit()
            logger.success(
                f"[Task] FaceNet detected {face_count_total} faces in {image_id}"
            )
        except Exception as e:
            logger.warning(f"[Task] FaceNet failed for {image_id}: {e}")

        # ── Mark completed ─────────────────────────────────────
        image_record.processing_status = "completed"
        db.commit()
        logger.success(
            f"[Task] Image processing completed: {image_id} "
            f"(objects={detected_count}, texts={text_count}, faces={face_count_total})"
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
