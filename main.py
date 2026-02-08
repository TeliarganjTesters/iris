import time
import uuid
import io
from pathlib import Path
from contextlib import asynccontextmanager

import torch
import clip
from PIL import Image as PILImage
from loguru import logger
from ultralytics import YOLO
import easyocr
import numpy as np

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from database import get_db, init_db
from models import Image, ImageEmbedding, DetectedObject, MediaFile, ExtractedText
from storage import DatabaseStorage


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


@app.get("/health")
async def health_check():
    """Health check endpoint to verify the API is running."""
    return {"status": "healthy", "message": "Iris API is up and running"}


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Iris API",
        "version": "0.2.0",
        "docs": "/docs"
    }


@app.get("/db-test")
async def test_database(db: AsyncSession = Depends(get_db)):
    """Test database connection."""
    try:
        result = await db.execute(select(1))
        return {"status": "connected", "result": result.scalar()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database connection failed: {str(e)}")


@app.post("/upload/image")
async def upload_image(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db)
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
    db: AsyncSession = Depends(get_db)
):
    """
    Upload a video file and store in PostgreSQL database.
    
    Accepts: mp4, mov, avi, mkv, webm, wmv
    Max size: 50MB
    """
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
    
    # Store file in database using storage abstraction
    storage = DatabaseStorage(db)
    media_file_id = await storage.save(
        content=content,
        content_type=file.content_type or "video/mp4",
        original_filename=file.filename
    )
    
    return {
        "message": "Video uploaded successfully",
        "id": media_file_id,
        "original_filename": file.filename,
        "size_bytes": len(content),
        "media_url": f"/media/{media_file_id}"
    }


@app.get("/media/{media_id}")
async def get_media(media_id: str, db: AsyncSession = Depends(get_db)):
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
async def delete_media(media_id: str, db: AsyncSession = Depends(get_db)):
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
    db: AsyncSession = Depends(get_db)
):
    """List all uploaded images with pagination."""
    result = await db.execute(
        select(Image)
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
async def get_image_details(image_id: str, db: AsyncSession = Depends(get_db)):
    """Get details of a specific image by ID."""
    try:
        image_uuid = uuid.UUID(image_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image ID format")
    
    result = await db.execute(
        select(Image).where(Image.id == image_uuid)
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
    db: AsyncSession = Depends(get_db)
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
    
    # 2. Fetch all images with their embeddings, objects, and texts
    result = await db.execute(
        select(Image)
        .options(
            selectinload(Image.embedding),
            selectinload(Image.detected_objects),
            selectinload(Image.extracted_texts)
        )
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
