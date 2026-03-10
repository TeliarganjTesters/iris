import time
import uuid
import io
import tempfile
from pathlib import Path
from contextlib import asynccontextmanager

import torch
import clip
import cv2
from PIL import Image as PILImage
from loguru import logger
from ultralytics import YOLO
import easyocr
import numpy as np

from pydantic import BaseModel, Field
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, status
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from database import get_db, init_db
from models import (
    Image, ImageEmbedding, DetectedObject, MediaFile, ExtractedText,
    Video, VideoFrame, FrameEmbedding, FrameDetectedObject, FrameExtractedText,
    User
)
from storage import DatabaseStorage
from auth import hash_password, verify_password, create_access_token, get_current_user


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events."""
    # Startup: Initialize database tables
    logger.info("Initializing database...")
    await init_db()
    logger.success("Database initialized successfully!")
    
    # Load CLIP model
    logger.info("Loading CLIP model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    app.state.clip_model = model
    app.state.clip_preprocess = preprocess
    app.state.device = device
    logger.success(f"CLIP model loaded successfully on {device}!")
    
    # Load YOLOv8 model
    logger.info("Loading YOLOv8 model...")
    yolo_model = YOLO("yolov8n.pt")  # nano model for speed, can use yolov8s/m/l/x for accuracy
    app.state.yolo_model = yolo_model
    logger.success("YOLOv8 model loaded successfully!")
    
    # Load EasyOCR model
    logger.info("Loading EasyOCR model...")
    ocr_reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
    app.state.ocr_reader = ocr_reader
    logger.success(f"EasyOCR model loaded successfully (GPU: {torch.cuda.is_available()})!")
    
    yield
    
    # Shutdown: Cleanup
    logger.info("Shutting down...")
    if hasattr(app.state, 'clip_model'):
        del app.state.clip_model
        del app.state.clip_preprocess
        logger.info("CLIP model unloaded.")
    if hasattr(app.state, 'yolo_model'):
        del app.state.yolo_model
        logger.info("YOLOv8 model unloaded.")
    if hasattr(app.state, 'ocr_reader'):
        del app.state.ocr_reader
        logger.info("EasyOCR model unloaded.")


app = FastAPI(
    title="Iris API",
    description="Image Recognition and Indexing Service",
    version="0.2.0",
    lifespan=lifespan
)

# Configuration - Images
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
MAX_IMAGE_SIZE = 20 * 1024 * 1024  # 20MB

# Configuration - Videos (reduced for DB storage)
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".wmv"}
MAX_VIDEO_SIZE = 50 * 1024 * 1024  # 50MB (reduced from 500MB for DB storage)
FRAME_EXTRACTION_INTERVAL = 1.0  # Extract 1 frame per second


# --- Pydantic schemas for auth ---
class AuthRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=150)
    password: str = Field(..., min_length=6)


# ──────────────────────────────────────────────
# Auth endpoints
# ──────────────────────────────────────────────

@app.post("/auth/register", status_code=status.HTTP_201_CREATED)
async def register_user(body: AuthRequest, db: AsyncSession = Depends(get_db)):
    """
    Register a new user.

    - **username**: 3-150 characters, must be unique.
    - **password**: minimum 6 characters (stored as bcrypt hash).
    """
    # Check for duplicate username
    result = await db.execute(select(User).where(User.username == body.username))
    if result.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Username already taken"
        )

    user = User(
        username=body.username,
        hashed_password=hash_password(body.password)
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)

    logger.success(f"New user registered: '{body.username}'")
    return {
        "id": str(user.id),
        "username": user.username,
        "message": "User registered successfully"
    }


@app.post("/auth/login")
async def login_user(body: AuthRequest, db: AsyncSession = Depends(get_db)):
    """
    Authenticate a user and return a JWT.

    - On success returns `{ access_token, token_type }` .
    - On failure returns `401 Unauthorized`.
    """
    result = await db.execute(select(User).where(User.username == body.username))
    user = result.scalar_one_or_none()

    if user is None or not verify_password(body.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password"
        )

    token = create_access_token({
        "sub": str(user.id),
        "username": user.username
    })

    logger.success(f"User logged in: '{body.username}'")
    return {
        "access_token": token,
        "token_type": "bearer"
    }


# ──────────────────────────────────────────────
# General endpoints
# ──────────────────────────────────────────────

@app.get("/health")
async def health_check():
    """Health check endpoint to verify the API is running."""
    return {"status": "healthy", "message": "Iris API is up and running"}


@app.get("/")
async def root(current_user: dict = Depends(get_current_user)):
    """Root endpoint with API information."""
    return {
        "name": "Iris API",
        "version": "0.2.0",
        "docs": "/docs"
    }


@app.get("/db-test")
async def test_database(db: AsyncSession = Depends(get_db), current_user: dict = Depends(get_current_user)):
    """Test database connection."""
    try:
        result = await db.execute(select(1))
        return {"status": "connected", "result": result.scalar()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database connection failed: {str(e)}")


@app.post("/upload/image")
async def upload_image(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Upload an image file, store in PostgreSQL database, and generate CLIP embeddings.
    
    Accepts: jpg, jpeg, png, webp, gif
    Max size: 20MB
    """
    logger.info(f"Received image upload request: '{file.filename}'")
    
    # Validate file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"File type not allowed. Allowed types: {', '.join(ALLOWED_IMAGE_EXTENSIONS)}"
        )
    
    # Read file content
    content = await file.read()
    
    # Validate file size
    if len(content) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {MAX_IMAGE_SIZE // (1024*1024)}MB"
        )
    
    # Store file in database using storage abstraction
    storage = DatabaseStorage(db)
    media_file_id = await storage.save(
        content=content,
        content_type=file.content_type or "application/octet-stream",
        original_filename=file.filename
    )
    
    # Generate unique filename for reference
    unique_filename = f"{uuid.uuid4()}{file_ext}"
    
    # Create image metadata record
    image_record = Image(
        filename=unique_filename,
        original_filename=file.filename,
        user_id=uuid.UUID(current_user["sub"]),
        media_file_id=uuid.UUID(media_file_id),
        file_size=len(content),
        mime_type=file.content_type
    )
    
    db.add(image_record)
    await db.commit()
    await db.refresh(image_record)
    
    # Generate CLIP embedding
    try:
        embedding_start_time = time.perf_counter()
        
        # Load image from bytes
        pil_image = PILImage.open(io.BytesIO(content)).convert("RGB")
        
        # Get CLIP model from app state
        clip_model = app.state.clip_model
        preprocess = app.state.clip_preprocess
        device = app.state.device
        
        # Preprocess and generate embedding
        image_tensor = preprocess(pil_image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            image_features = clip_model.encode_image(image_tensor)
            # Normalize the embedding
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        # Convert to list of floats for storage
        embedding_list = image_features.squeeze().cpu().numpy().tolist()
        
        embedding_elapsed_time = time.perf_counter() - embedding_start_time
        logger.success(f"CLIP embedding generated in {embedding_elapsed_time:.3f}s for '{file.filename}'")
        
        # Create and save embedding record
        embedding_record = ImageEmbedding(
            image_id=image_record.id,
            embedding=embedding_list,
            model_name="ViT-B/32"
        )
        
        db.add(embedding_record)
        await db.commit()
        
        embedding_generated = True
    except Exception as e:
        # Log the error but don't fail the upload
        logger.warning(f"Failed to generate CLIP embedding: {e}")
        embedding_generated = False
    
    # Run YOLOv8 object detection
    detected_objects_count = 0
    try:
        yolo_start_time = time.perf_counter()
        
        # Get YOLO model from app state
        yolo_model = app.state.yolo_model
        
        # Run inference on the PIL image
        results = yolo_model(pil_image, verbose=False)
        
        # Process detection results
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for i in range(len(boxes)):
                    # Get box coordinates (normalized to 0-1)
                    box = boxes.xyxyn[i].cpu().numpy()  # x1, y1, x2, y2 normalized
                    x1, y1, x2, y2 = box
                    
                    # Convert to x, y, width, height format
                    bbox_x = float(x1)
                    bbox_y = float(y1)
                    bbox_width = float(x2 - x1)
                    bbox_height = float(y2 - y1)
                    
                    # Get class info
                    class_id = int(boxes.cls[i].cpu().numpy())
                    confidence = float(boxes.conf[i].cpu().numpy())
                    class_name = result.names[class_id]
                    
                    # Create detected object record
                    detected_obj = DetectedObject(
                        image_id=image_record.id,
                        class_name=class_name,
                        class_id=class_id,
                        confidence=confidence,
                        bbox_x=bbox_x,
                        bbox_y=bbox_y,
                        bbox_width=bbox_width,
                        bbox_height=bbox_height
                    )
                    db.add(detected_obj)
                    detected_objects_count += 1
        
        await db.commit()
        
        yolo_elapsed_time = time.perf_counter() - yolo_start_time
        logger.success(f"YOLOv8 detection completed in {yolo_elapsed_time:.3f}s - found {detected_objects_count} objects in '{file.filename}'")
        
    except Exception as e:
        logger.warning(f"Failed to run YOLOv8 detection: {e}")
    
    # Run EasyOCR text detection
    extracted_texts_count = 0
    try:
        ocr_start_time = time.perf_counter()
        
        # Get OCR reader from app state
        ocr_reader = app.state.ocr_reader
        
        # Get image dimensions for normalization
        img_width, img_height = pil_image.size
        
        # Run OCR inference
        img_array = np.array(pil_image)
        results = ocr_reader.readtext(img_array)
        
        # Process OCR results
        for (bbox, text, confidence) in results:
            # bbox is [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]
            x1, y1 = bbox[0]
            x2, y2 = bbox[2]
            
            # Normalize coordinates to 0-1
            bbox_x = float(x1) / img_width
            bbox_y = float(y1) / img_height
            bbox_width = float(x2 - x1) / img_width
            bbox_height = float(y2 - y1) / img_height
            
            # Create extracted text record
            extracted_text = ExtractedText(
                image_id=image_record.id,
                text=text,
                confidence=float(confidence),
                bbox_x=bbox_x,
                bbox_y=bbox_y,
                bbox_width=bbox_width,
                bbox_height=bbox_height
            )
            db.add(extracted_text)
            extracted_texts_count += 1
        
        await db.commit()
        
        ocr_elapsed_time = time.perf_counter() - ocr_start_time
        logger.success(f"EasyOCR completed in {ocr_elapsed_time:.3f}s - found {extracted_texts_count} text regions in '{file.filename}'")
        
    except Exception as e:
        logger.warning(f"Failed to run EasyOCR: {e}")
    
    return {
        "message": "Image uploaded successfully",
        "id": str(image_record.id),
        "user_id": current_user["sub"],
        "filename": unique_filename,
        "original_filename": file.filename,
        "size_bytes": len(content),
        "media_url": f"/media/{media_file_id}",
        "embedding_generated": embedding_generated,
        "detected_objects_count": detected_objects_count,
        "extracted_texts_count": extracted_texts_count
    }


@app.post("/upload/video")
async def upload_video(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Upload a video file, extract frames, and run CLIP/YOLO/OCR on each frame.
    
    Accepts: mp4, mov, avi, mkv, webm, wmv
    Max size: 50MB
    """
    logger.info(f"Received video upload request: '{file.filename}'")
    total_start_time = time.perf_counter()
    
    # Validate file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"File type not allowed. Allowed types: {', '.join(ALLOWED_VIDEO_EXTENSIONS)}"
        )
    
    # Read file content
    content = await file.read()
    
    # Validate file size
    if len(content) > MAX_VIDEO_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {MAX_VIDEO_SIZE // (1024*1024)}MB"
        )
    
    # Store video file in database using storage abstraction
    storage = DatabaseStorage(db)
    media_file_id = await storage.save(
        content=content,
        content_type=file.content_type or "video/mp4",
        original_filename=file.filename
    )
    
    # Generate unique filename for reference
    unique_filename = f"{uuid.uuid4()}{file_ext}"
    
    # Write video to temp file for OpenCV processing
    with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as tmp_file:
        tmp_file.write(content)
        tmp_path = tmp_file.name
    
    try:
        # Extract video metadata using OpenCV
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_seconds = frame_count_total / fps if fps > 0 else 0
        
        logger.info(f"Video metadata: {width}x{height}, {fps:.2f}fps, {duration_seconds:.2f}s, {frame_count_total} total frames")
        
        # Create video record
        video_record = Video(
            filename=unique_filename,
            original_filename=file.filename,
            user_id=uuid.UUID(current_user["sub"]),
            media_file_id=uuid.UUID(media_file_id),
            duration_seconds=duration_seconds,
            fps=fps,
            width=width,
            height=height,
            frame_count=0,  # Will update after extraction
            file_size=len(content),
            mime_type=file.content_type,
            processing_status="processing"
        )
        
        db.add(video_record)
        await db.commit()
        await db.refresh(video_record)
        
        # Calculate frame extraction interval
        frames_to_skip = int(fps * FRAME_EXTRACTION_INTERVAL) if fps > 0 else 1
        frames_to_skip = max(1, frames_to_skip)  # At least 1 frame interval
        
        # Get ML models from app state
        clip_model = app.state.clip_model
        preprocess = app.state.clip_preprocess
        device = app.state.device
        yolo_model = app.state.yolo_model
        ocr_reader = app.state.ocr_reader
        
        extracted_frame_count = 0
        total_objects_detected = 0
        total_texts_extracted = 0
        frame_number = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Only process frames at the specified interval
            if frame_number % frames_to_skip == 0:
                timestamp_seconds = frame_number / fps if fps > 0 else 0
                
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = PILImage.fromarray(frame_rgb)
                
                # Encode frame as JPEG
                img_byte_arr = io.BytesIO()
                pil_image.save(img_byte_arr, format='JPEG', quality=85)
                frame_data = img_byte_arr.getvalue()
                
                # Create frame record
                frame_record = VideoFrame(
                    video_id=video_record.id,
                    frame_number=extracted_frame_count,
                    timestamp_seconds=timestamp_seconds,
                    frame_data=frame_data,
                    width=width,
                    height=height
                )
                db.add(frame_record)
                await db.flush()  # Get frame ID without committing
                
                # 1. Generate CLIP embedding
                try:
                    image_tensor = preprocess(pil_image).unsqueeze(0).to(device)
                    with torch.no_grad():
                        image_features = clip_model.encode_image(image_tensor)
                        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    embedding_list = image_features.squeeze().cpu().numpy().tolist()
                    
                    embedding_record = FrameEmbedding(
                        frame_id=frame_record.id,
                        embedding=embedding_list,
                        model_name="ViT-B/32"
                    )
                    db.add(embedding_record)
                except Exception as e:
                    logger.warning(f"Failed to generate CLIP embedding for frame {extracted_frame_count}: {e}")
                
                # 2. Run YOLOv8 object detection
                try:
                    results = yolo_model(pil_image, verbose=False)
                    for result in results:
                        boxes = result.boxes
                        if boxes is not None:
                            for i in range(len(boxes)):
                                box = boxes.xyxyn[i].cpu().numpy()
                                x1, y1, x2, y2 = box
                                
                                class_id = int(boxes.cls[i].cpu().numpy())
                                confidence = float(boxes.conf[i].cpu().numpy())
                                class_name = result.names[class_id]
                                
                                detected_obj = FrameDetectedObject(
                                    frame_id=frame_record.id,
                                    class_name=class_name,
                                    class_id=class_id,
                                    confidence=confidence,
                                    bbox_x=float(x1),
                                    bbox_y=float(y1),
                                    bbox_width=float(x2 - x1),
                                    bbox_height=float(y2 - y1)
                                )
                                db.add(detected_obj)
                                total_objects_detected += 1
                except Exception as e:
                    logger.warning(f"Failed to run YOLO for frame {extracted_frame_count}: {e}")
                
                # 3. Run EasyOCR text extraction
                try:
                    img_array = np.array(pil_image)
                    ocr_results = ocr_reader.readtext(img_array)
                    
                    for (bbox, text, confidence) in ocr_results:
                        x1, y1 = bbox[0]
                        x2, y2 = bbox[2]
                        
                        extracted_text = FrameExtractedText(
                            frame_id=frame_record.id,
                            text=text,
                            confidence=float(confidence),
                            bbox_x=float(x1) / width,
                            bbox_y=float(y1) / height,
                            bbox_width=float(x2 - x1) / width,
                            bbox_height=float(y2 - y1) / height
                        )
                        db.add(extracted_text)
                        total_texts_extracted += 1
                except Exception as e:
                    logger.warning(f"Failed to run OCR for frame {extracted_frame_count}: {e}")
                
                extracted_frame_count += 1
                
                # Update progress every 10 frames
                if extracted_frame_count % 10 == 0:
                    video_record.processed_frames = extracted_frame_count
                    await db.commit()
                    logger.info(f"Processed {extracted_frame_count} frames...")
            
            frame_number += 1
        
        cap.release()
        
        # Update final video record
        video_record.frame_count = extracted_frame_count
        video_record.processed_frames = extracted_frame_count
        video_record.processing_status = "completed"
        await db.commit()
        
        total_elapsed = time.perf_counter() - total_start_time
        logger.success(
            f"Video processing completed in {total_elapsed:.2f}s - "
            f"{extracted_frame_count} frames, {total_objects_detected} objects, {total_texts_extracted} texts"
        )
        
        return {
            "message": "Video uploaded and processed successfully",
            "video_id": str(video_record.id),
            "user_id": current_user["sub"],
            "filename": unique_filename,
            "original_filename": file.filename,
            "size_bytes": len(content),
            "media_url": f"/media/{media_file_id}",
            "duration_seconds": round(duration_seconds, 2),
            "fps": round(fps, 2),
            "dimensions": {"width": width, "height": height},
            "frame_count": extracted_frame_count,
            "total_objects_detected": total_objects_detected,
            "total_texts_extracted": total_texts_extracted,
            "processing_time_seconds": round(total_elapsed, 2)
        }
        
    except Exception as e:
        # Update video status on failure
        if 'video_record' in locals():
            video_record.processing_status = "failed"
            await db.commit()
        logger.error(f"Video processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Video processing failed: {str(e)}")
    
    finally:
        # Clean up temp file
        import os
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.get("/media/{media_id}")
async def get_media(media_id: str, db: AsyncSession = Depends(get_db), current_user: dict = Depends(get_current_user)):
    """
    Retrieve a media file (image or video) by ID.
    Returns the raw file content with appropriate content type.
    """
    storage = DatabaseStorage(db)
    result = await storage.get(media_id)
    
    if result is None:
        raise HTTPException(status_code=404, detail="Media file not found")
    
    content, content_type = result
    return Response(content=content, media_type=content_type)


@app.delete("/media/{media_id}")
async def delete_media(media_id: str, db: AsyncSession = Depends(get_db), current_user: dict = Depends(get_current_user)):
    """Delete a media file by ID."""
    storage = DatabaseStorage(db)
    deleted = await storage.delete(media_id)
    
    if not deleted:
        raise HTTPException(status_code=404, detail="Media file not found")
    
    return {"message": "Media file deleted successfully", "id": media_id}


@app.get("/images")
async def list_images(
    skip: int = 0,
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """List all uploaded images for the authenticated user with pagination."""
    user_uuid = uuid.UUID(current_user["sub"])
    result = await db.execute(
        select(Image)
        .where(Image.user_id == user_uuid)
        .order_by(Image.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    images = result.scalars().all()
    
    return {
        "images": [
            {
                "id": str(img.id),
                "filename": img.filename,
                "original_filename": img.original_filename,
                "file_size": img.file_size,
                "media_url": f"/media/{img.media_file_id}" if img.media_file_id else img.storage_url,
                "created_at": img.created_at.isoformat()
            }
            for img in images
        ],
        "skip": skip,
        "limit": limit
    }


@app.get("/images/{image_id}")
async def get_image_details(image_id: str, db: AsyncSession = Depends(get_db), current_user: dict = Depends(get_current_user)):
    """Get details of a specific image by ID."""
    try:
        image_uuid = uuid.UUID(image_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image ID format")
    
    user_uuid = uuid.UUID(current_user["sub"])
    result = await db.execute(
        select(Image)
        .options(
            selectinload(Image.embedding),
            selectinload(Image.detected_objects),
            selectinload(Image.extracted_texts)
        )
        .where(Image.id == image_uuid, Image.user_id == user_uuid)
    )
    image = result.scalar_one_or_none()
    
    if not image:
        raise HTTPException(status_code=404, detail="Image not found")
    
    return {
        "id": str(image.id),
        "filename": image.filename,
        "original_filename": image.original_filename,
        "media_url": f"/media/{image.media_file_id}" if image.media_file_id else image.storage_url,
        "file_size": image.file_size,
        "mime_type": image.mime_type,
        "width": image.width,
        "height": image.height,
        "created_at": image.created_at.isoformat(),
        "updated_at": image.updated_at.isoformat(),
        "has_embedding": image.embedding is not None,
        "detected_objects_count": len(image.detected_objects) if image.detected_objects else 0,
        "extracted_texts_count": len(image.extracted_texts) if image.extracted_texts else 0
    }


@app.get("/search")
async def search_images(
    query: str,
    limit: int = 20,
    clip_weight: float = 0.5,
    object_weight: float = 0.3,
    text_weight: float = 0.2,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Search images using hybrid approach:
    - CLIP semantic similarity
    - Exact object name matching (YOLO classes)
    - Token overlap for OCR text
    
    Returns ranked results with individual scores.
    """
    search_start = time.perf_counter()
    logger.info(f"Search query: '{query}'")
    
    # Tokenize query for object and text matching
    query_tokens = set(query.lower().split())
    
    # 1. Encode query text using CLIP
    clip_model = app.state.clip_model
    device = app.state.device
    
    query_text = clip.tokenize([query]).to(device)
    with torch.no_grad():
        query_embedding = clip_model.encode_text(query_text)
        query_embedding = query_embedding / query_embedding.norm(dim=-1, keepdim=True)
    query_embedding_np = query_embedding.squeeze().cpu().numpy()
    
    # 2. Fetch all images for the authenticated user with their embeddings, objects, and texts
    user_uuid = uuid.UUID(current_user["sub"])
    result = await db.execute(
        select(Image)
        .options(
            selectinload(Image.embedding),
            selectinload(Image.detected_objects),
            selectinload(Image.extracted_texts)
        )
        .where(Image.user_id == user_uuid)
    )
    images = result.scalars().all()
    
    # Collect scores for each image
    image_scores = []
    
    for image in images:
        scores = {
            'clip': 0.0,
            'object': 0.0,
            'text': 0.0,
            'final': 0.0
        }
        matched_objects = []
        matched_texts = []
        
        # CLIP similarity score
        if image.embedding:
            image_emb = np.array(image.embedding.embedding)
            # Cosine similarity (embeddings are already normalized)
            clip_score = float(np.dot(query_embedding_np, image_emb))
            # Clamp to 0-1 range (cosine can be negative)
            scores['clip'] = max(0.0, clip_score)
        
        # Object matching score
        if image.detected_objects:
            max_obj_confidence = 0.0
            for obj in image.detected_objects:
                if obj.class_name.lower() in query_tokens:
                    matched_objects.append(obj.class_name)
                    max_obj_confidence = max(max_obj_confidence, obj.confidence)
            scores['object'] = max_obj_confidence
        
        # Text matching score (token overlap)
        if image.extracted_texts:
            max_text_confidence = 0.0
            for text_region in image.extracted_texts:
                extracted_lower = text_region.text.lower()
                # Check if any query token appears in extracted text
                for token in query_tokens:
                    if token in extracted_lower:
                        if text_region.text not in matched_texts:
                            matched_texts.append(text_region.text)
                        max_text_confidence = max(max_text_confidence, text_region.confidence)
            scores['text'] = max_text_confidence
        
        # Compute final weighted score
        scores['final'] = (
            clip_weight * scores['clip'] +
            object_weight * scores['object'] +
            text_weight * scores['text']
        )
        
        image_scores.append({
            'image': image,
            'scores': scores,
            'matched_objects': matched_objects,
            'matched_texts': matched_texts
        })
    
    # Sort by final score descending
    image_scores.sort(key=lambda x: x['scores']['final'], reverse=True)
    
    # Take top results
    top_results = image_scores[:limit]
    
    search_elapsed = time.perf_counter() - search_start
    logger.success(f"Search completed in {search_elapsed*1000:.1f}ms - found {len(top_results)} results for '{query}'")
    
    return {
        "query": query,
        "results": [
            {
                "image_id": str(item['image'].id),
                "media_url": f"/media/{item['image'].media_file_id}" if item['image'].media_file_id else item['image'].storage_url,
                "original_filename": item['image'].original_filename,
                "scores": {
                    "clip": round(item['scores']['clip'], 4),
                    "object": round(item['scores']['object'], 4),
                    "text": round(item['scores']['text'], 4),
                    "final": round(item['scores']['final'], 4)
                },
                "matched_objects": list(set(item['matched_objects'])),
                "matched_texts": item['matched_texts'][:5]  # Limit text matches shown
            }
            for item in top_results
        ],
        "total_results": len(top_results),
        "search_time_ms": round(search_elapsed * 1000, 1),
        "weights": {
            "clip": clip_weight,
            "object": object_weight,
            "text": text_weight
        }
    }


@app.get("/search/videos")
async def search_videos(
    query: str,
    limit: int = 10,
    clip_weight: float = 0.5,
    object_weight: float = 0.3,
    text_weight: float = 0.2,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Search videos using hybrid approach across all frames:
    - CLIP semantic similarity (best frame embedding match)
    - Exact object name matching (YOLO classes across frames)
    - Token overlap for OCR text (text extracted from frames)
    
    Each video is scored by aggregating the best scores from its frames.
    Returns ranked results with individual scores and best matching frame info.
    """
    search_start = time.perf_counter()
    logger.info(f"Video search query: '{query}'")
    
    # Tokenize query for object and text matching
    query_tokens = set(query.lower().split())
    
    # 1. Encode query text using CLIP
    clip_model = app.state.clip_model
    device = app.state.device
    
    query_text = clip.tokenize([query]).to(device)
    with torch.no_grad():
        query_embedding = clip_model.encode_text(query_text)
        query_embedding = query_embedding / query_embedding.norm(dim=-1, keepdim=True)
    query_embedding_np = query_embedding.squeeze().cpu().numpy()
    
    # 2. Fetch all videos for the authenticated user with their frames and frame-level data
    user_uuid = uuid.UUID(current_user["sub"])
    result = await db.execute(
        select(Video)
        .options(
            selectinload(Video.frames)
            .selectinload(VideoFrame.embedding)
        )
        .where(Video.processing_status == "completed", Video.user_id == user_uuid)
    )
    videos = result.scalars().all()
    
    # Also load detected objects and extracted texts for each video's frames
    video_scores = []
    
    for video in videos:
        scores = {
            'clip': 0.0,
            'object': 0.0,
            'text': 0.0,
            'final': 0.0
        }
        best_clip_frame = None
        best_clip_score = 0.0
        all_matched_objects = []
        all_matched_texts = []
        
        # Load frame-level detected objects and extracted texts
        frame_ids = [frame.id for frame in video.frames]
        
        if not frame_ids:
            continue
        
        # Fetch detected objects for all frames in this video
        obj_result = await db.execute(
            select(FrameDetectedObject)
            .where(FrameDetectedObject.frame_id.in_(frame_ids))
        )
        all_frame_objects = obj_result.scalars().all()
        
        # Group objects by frame_id
        objects_by_frame = {}
        for obj in all_frame_objects:
            objects_by_frame.setdefault(obj.frame_id, []).append(obj)
        
        # Fetch extracted texts for all frames in this video
        text_result = await db.execute(
            select(FrameExtractedText)
            .where(FrameExtractedText.frame_id.in_(frame_ids))
        )
        all_frame_texts = text_result.scalars().all()
        
        # Group texts by frame_id
        texts_by_frame = {}
        for txt in all_frame_texts:
            texts_by_frame.setdefault(txt.frame_id, []).append(txt)
        
        # Score each frame and take the best per signal
        for frame in video.frames:
            # CLIP similarity - find best matching frame
            if frame.embedding:
                frame_emb = np.array(frame.embedding.embedding)
                clip_score = float(np.dot(query_embedding_np, frame_emb))
                clip_score = max(0.0, clip_score)
                
                if clip_score > best_clip_score:
                    best_clip_score = clip_score
                    best_clip_frame = frame
            
            # Object matching - check objects in this frame
            frame_objects = objects_by_frame.get(frame.id, [])
            for obj in frame_objects:
                if obj.class_name.lower() in query_tokens:
                    all_matched_objects.append({
                        "class_name": obj.class_name,
                        "confidence": obj.confidence,
                        "frame_number": frame.frame_number,
                        "timestamp": frame.timestamp_seconds
                    })
                    scores['object'] = max(scores['object'], obj.confidence)
            
            # Text matching - check extracted text in this frame
            frame_texts = texts_by_frame.get(frame.id, [])
            for text_region in frame_texts:
                extracted_lower = text_region.text.lower()
                for token in query_tokens:
                    if token in extracted_lower:
                        all_matched_texts.append({
                            "text": text_region.text,
                            "confidence": text_region.confidence,
                            "frame_number": frame.frame_number,
                            "timestamp": frame.timestamp_seconds
                        })
                        scores['text'] = max(scores['text'], text_region.confidence)
        
        scores['clip'] = best_clip_score
        
        # Compute final weighted score
        scores['final'] = (
            clip_weight * scores['clip'] +
            object_weight * scores['object'] +
            text_weight * scores['text']
        )
        
        # Deduplicate matched objects by class name (keep highest confidence)
        unique_objects = {}
        for obj in all_matched_objects:
            key = obj['class_name']
            if key not in unique_objects or obj['confidence'] > unique_objects[key]['confidence']:
                unique_objects[key] = obj
        
        # Deduplicate matched texts
        unique_texts = {}
        for txt in all_matched_texts:
            key = txt['text']
            if key not in unique_texts or txt['confidence'] > unique_texts[key]['confidence']:
                unique_texts[key] = txt
        
        video_scores.append({
            'video': video,
            'scores': scores,
            'best_clip_frame': best_clip_frame,
            'matched_objects': list(unique_objects.values()),
            'matched_texts': list(unique_texts.values())
        })
    
    # Sort by final score descending
    video_scores.sort(key=lambda x: x['scores']['final'], reverse=True)
    
    # Take top k results
    top_results = video_scores[:limit]
    
    search_elapsed = time.perf_counter() - search_start
    logger.success(f"Video search completed in {search_elapsed*1000:.1f}ms - found {len(top_results)} results for '{query}'")
    
    return {
        "query": query,
        "results": [
            {
                "video_id": str(item['video'].id),
                "original_filename": item['video'].original_filename,
                "media_url": f"/media/{item['video'].media_file_id}" if item['video'].media_file_id else None,
                "duration_seconds": round(item['video'].duration_seconds, 2) if item['video'].duration_seconds else None,
                "frame_count": item['video'].frame_count,
                "scores": {
                    "clip": round(item['scores']['clip'], 4),
                    "object": round(item['scores']['object'], 4),
                    "text": round(item['scores']['text'], 4),
                    "final": round(item['scores']['final'], 4)
                },
                "best_matching_frame": {
                    "frame_id": str(item['best_clip_frame'].id),
                    "frame_number": item['best_clip_frame'].frame_number,
                    "timestamp_seconds": round(item['best_clip_frame'].timestamp_seconds, 2),
                    "image_url": f"/videos/{item['video'].id}/frames/{item['best_clip_frame'].id}/image"
                } if item['best_clip_frame'] else None,
                "matched_objects": item['matched_objects'][:10],
                "matched_texts": item['matched_texts'][:5]
            }
            for item in top_results
        ],
        "total_results": len(top_results),
        "search_time_ms": round(search_elapsed * 1000, 1),
        "weights": {
            "clip": clip_weight,
            "object": object_weight,
            "text": text_weight
        }
    }


@app.get("/videos")
async def list_videos(
    skip: int = 0,
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """List all uploaded videos for the authenticated user with pagination."""
    user_uuid = uuid.UUID(current_user["sub"])
    result = await db.execute(
        select(Video)
        .where(Video.user_id == user_uuid)
        .order_by(Video.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    videos = result.scalars().all()
    
    return {
        "videos": [
            {
                "id": str(video.id),
                "filename": video.filename,
                "original_filename": video.original_filename,
                "duration_seconds": round(video.duration_seconds, 2) if video.duration_seconds else None,
                "fps": round(video.fps, 2) if video.fps else None,
                "dimensions": {"width": video.width, "height": video.height},
                "frame_count": video.frame_count,
                "file_size": video.file_size,
                "processing_status": video.processing_status,
                "media_url": f"/media/{video.media_file_id}" if video.media_file_id else None,
                "created_at": video.created_at.isoformat()
            }
            for video in videos
        ],
        "skip": skip,
        "limit": limit
    }


@app.get("/videos/{video_id}")
async def get_video_details(video_id: str, db: AsyncSession = Depends(get_db), current_user: dict = Depends(get_current_user)):
    """Get details of a specific video by ID."""
    try:
        video_uuid = uuid.UUID(video_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid video ID format")
    
    user_uuid = uuid.UUID(current_user["sub"])
    result = await db.execute(
        select(Video)
        .options(selectinload(Video.frames))
        .where(Video.id == video_uuid, Video.user_id == user_uuid)
    )
    video = result.scalar_one_or_none()
    
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    
    # Get aggregate stats from frames
    total_objects = 0
    total_texts = 0
    
    for frame in video.frames:
        # Load related data for each frame
        frame_result = await db.execute(
            select(VideoFrame)
            .options(
                selectinload(VideoFrame.detected_objects),
                selectinload(VideoFrame.extracted_texts)
            )
            .where(VideoFrame.id == frame.id)
        )
        loaded_frame = frame_result.scalar_one_or_none()
        if loaded_frame:
            total_objects += len(loaded_frame.detected_objects) if loaded_frame.detected_objects else 0
            total_texts += len(loaded_frame.extracted_texts) if loaded_frame.extracted_texts else 0
    
    return {
        "id": str(video.id),
        "filename": video.filename,
        "original_filename": video.original_filename,
        "media_url": f"/media/{video.media_file_id}" if video.media_file_id else None,
        "duration_seconds": round(video.duration_seconds, 2) if video.duration_seconds else None,
        "fps": round(video.fps, 2) if video.fps else None,
        "dimensions": {"width": video.width, "height": video.height},
        "frame_count": video.frame_count,
        "file_size": video.file_size,
        "mime_type": video.mime_type,
        "processing_status": video.processing_status,
        "processed_frames": video.processed_frames,
        "total_objects_detected": total_objects,
        "total_texts_extracted": total_texts,
        "created_at": video.created_at.isoformat(),
        "updated_at": video.updated_at.isoformat()
    }


@app.get("/videos/{video_id}/frames")
async def get_video_frames(
    video_id: str,
    skip: int = 0,
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """Get frames of a specific video with their analysis results."""
    try:
        video_uuid = uuid.UUID(video_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid video ID format")
    
    # Check video exists and belongs to the authenticated user
    user_uuid = uuid.UUID(current_user["sub"])
    result = await db.execute(select(Video).where(Video.id == video_uuid, Video.user_id == user_uuid))
    video = result.scalar_one_or_none()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    
    # Get frames with related data
    result = await db.execute(
        select(VideoFrame)
        .options(
            selectinload(VideoFrame.embedding),
            selectinload(VideoFrame.detected_objects),
            selectinload(VideoFrame.extracted_texts)
        )
        .where(VideoFrame.video_id == video_uuid)
        .order_by(VideoFrame.frame_number)
        .offset(skip)
        .limit(limit)
    )
    frames = result.scalars().all()
    
    return {
        "video_id": video_id,
        "frames": [
            {
                "id": str(frame.id),
                "frame_number": frame.frame_number,
                "timestamp_seconds": round(frame.timestamp_seconds, 2),
                "dimensions": {"width": frame.width, "height": frame.height},
                "has_embedding": frame.embedding is not None,
                "detected_objects": [
                    {
                        "class_name": obj.class_name,
                        "confidence": round(obj.confidence, 3),
                        "bbox": {
                            "x": round(obj.bbox_x, 4),
                            "y": round(obj.bbox_y, 4),
                            "width": round(obj.bbox_width, 4),
                            "height": round(obj.bbox_height, 4)
                        }
                    }
                    for obj in (frame.detected_objects or [])
                ],
                "extracted_texts": [
                    {
                        "text": text.text,
                        "confidence": round(text.confidence, 3)
                    }
                    for text in (frame.extracted_texts or [])
                ]
            }
            for frame in frames
        ],
        "skip": skip,
        "limit": limit,
        "total_frames": video.frame_count
    }


@app.get("/videos/{video_id}/frames/{frame_id}/image")
async def get_frame_image(
    video_id: str,
    frame_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """Get the raw image of a specific frame."""
    try:
        video_uuid = uuid.UUID(video_id)
        frame_uuid = uuid.UUID(frame_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid ID format")
    
    # Verify video belongs to the authenticated user
    user_uuid = uuid.UUID(current_user["sub"])
    video_result = await db.execute(select(Video).where(Video.id == video_uuid, Video.user_id == user_uuid))
    if video_result.scalar_one_or_none() is None:
        raise HTTPException(status_code=404, detail="Video not found")
    
    result = await db.execute(
        select(VideoFrame)
        .where(VideoFrame.id == frame_uuid, VideoFrame.video_id == video_uuid)
    )
    frame = result.scalar_one_or_none()
    
    if not frame:
        raise HTTPException(status_code=404, detail="Frame not found")
    
    return Response(content=frame.frame_data, media_type="image/jpeg")
