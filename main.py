import time
import os
import uuid
import tempfile
from pathlib import Path
from contextlib import asynccontextmanager

import clip
import cv2
from loguru import logger
import numpy as np
import torch

from pydantic import BaseModel, Field
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, status
from fastapi.responses import Response, RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, text
from sqlalchemy.orm import selectinload

from database import get_db, init_db
from models import (
    Image, Video, VideoFrame, FrameEmbedding,
    FrameDetectedObject, FrameExtractedText,
    User
)
from storage import DatabaseStorage, B2Storage
from auth import hash_password, verify_password, create_access_token, get_current_user
from tasks.image_tasks import process_image
from tasks.video_tasks import process_video
from tasks.device_utils import get_torch_device


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events."""
    # Startup: Initialize database tables
    logger.info("Initializing database...")
    await init_db()
    logger.success("Database initialized successfully!")
    
    # Load CLIP model (needed for search query encoding in FastAPI)
    # YOLO and EasyOCR are loaded by the Celery worker, not here.
    logger.info("Loading CLIP model...")
    device = get_torch_device()
    model, preprocess = clip.load("ViT-B/32", device=device)
    app.state.clip_model = model
    app.state.clip_preprocess = preprocess
    app.state.device = device
    logger.success(f"CLIP model loaded successfully on {device}!")
    
    yield
    
    # Shutdown: Cleanup
    logger.info("Shutting down...")
    if hasattr(app.state, 'clip_model'):
        del app.state.clip_model
        del app.state.clip_preprocess
        logger.info("CLIP model unloaded.")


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


@app.post("/upload/image", status_code=202)
async def upload_image(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Upload an image file and enqueue it for ML processing.
    Returns 202 Accepted immediately; processing happens in the background.
    
    Poll GET /images/{id} to check processing_status.
    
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
    
    # Store file in Object Storage using storage abstraction
    storage = B2Storage()
    storage_key = await storage.save(
        content=content,
        content_type=file.content_type or "application/octet-stream",
        original_filename=file.filename
    )
    
    # Generate unique filename for reference
    unique_filename = f"{uuid.uuid4()}{file_ext}"
    
    # Create image metadata record with pending status
    image_record = Image(
        filename=unique_filename,
        original_filename=file.filename,
        user_id=uuid.UUID(current_user["sub"]),
        media_file_id=None,
        storage_url=storage_key,
        file_size=len(content),
        mime_type=file.content_type,
        processing_status="pending",
    )
    
    db.add(image_record)
    await db.commit()
    await db.refresh(image_record)
    
    # Enqueue background ML processing
    process_image.delay(str(image_record.id))
    logger.info(f"Image '{file.filename}' enqueued for processing (id={image_record.id})")
    
    return {
        "message": "Image uploaded, processing started",
        "id": str(image_record.id),
        "user_id": current_user["sub"],
        "filename": unique_filename,
        "original_filename": file.filename,
        "size_bytes": len(content),
        "media_url": f"/media/{storage_key}",
        "processing_status": "pending",
        "status_url": f"/images/{image_record.id}",
    }


@app.post("/upload/video", status_code=202)
async def upload_video(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Upload a video file and enqueue it for background processing.
    Returns 202 Accepted immediately; frame extraction + ML processing
    happens in a Celery worker.
    
    Poll GET /videos/{id} to check processing_status.
    
    Accepts: mp4, mov, avi, mkv, webm, wmv
    Max size: 50MB
    """
    logger.info(f"Received video upload request: '{file.filename}'")
    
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
    storage = B2Storage()
    storage_key = await storage.save(
        content=content,
        content_type=file.content_type or "video/mp4",
        original_filename=file.filename
    )
    
    # Generate unique filename for reference
    unique_filename = f"{uuid.uuid4()}{file_ext}"
    
    # Extract basic video metadata using OpenCV (quick, no ML)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as tmp_file:
            tmp_file.write(content)
            tmp_path = tmp_file.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_seconds = frame_count_total / fps if fps > 0 else 0
        cap.release()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    # Create video record with pending status
    video_record = Video(
        filename=unique_filename,
        original_filename=file.filename,
        user_id=uuid.UUID(current_user["sub"]),
        media_file_id=None,
        storage_url=storage_key,
        duration_seconds=duration_seconds,
        fps=fps,
        width=width,
        height=height,
        frame_count=0,
        file_size=len(content),
        mime_type=file.content_type,
        processing_status="pending",
    )
    
    db.add(video_record)
    await db.commit()
    await db.refresh(video_record)
    
    # Enqueue background frame extraction + ML processing
    process_video.delay(str(video_record.id))
    logger.info(f"Video '{file.filename}' enqueued for processing (id={video_record.id})")
    
    return {
        "message": "Video uploaded, processing started",
        "video_id": str(video_record.id),
        "user_id": current_user["sub"],
        "filename": unique_filename,
        "original_filename": file.filename,
        "size_bytes": len(content),
        "media_url": f"/media/{storage_key}",
        "duration_seconds": round(duration_seconds, 2),
        "fps": round(fps, 2),
        "dimensions": {"width": width, "height": height},
        "processing_status": "pending",
        "status_url": f"/videos/{video_record.id}",
    }


@app.get("/media/{media_id:path}")
async def get_media(media_id: str, db: AsyncSession = Depends(get_db)):
    """
    Retrieve a media file (image or video) by ID or Storage Key.
    Returns a redirect to a presigned URL if B2 is enabled, else raw file content.
    """
    is_uuid = False
    try:
        if len(media_id) == 36:
            uuid.UUID(media_id)
            is_uuid = True
    except ValueError:
        pass

    if is_uuid:
        storage = DatabaseStorage(db)
        result = await storage.get(media_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Media file not found")
        content, content_type = result
        return Response(content=content, media_type=content_type)
        
    try:
        storage = B2Storage()
        url = await storage.get_url(media_id)
        if not url:
            raise HTTPException(status_code=404, detail="Media file not found in B2")
        return RedirectResponse(url=url)
    except Exception as e:
        logger.error(f"Error fetching media URL: {e}")
        raise HTTPException(status_code=500, detail="Storage backend error")


@app.delete("/media/{media_id:path}")
async def delete_media(media_id: str, db: AsyncSession = Depends(get_db), current_user: dict = Depends(get_current_user)):
    """Delete a media file by ID or B2 path."""
    is_uuid = False
    try:
        if len(media_id) == 36:
            uuid.UUID(media_id)
            is_uuid = True
    except ValueError:
        pass

    if is_uuid:
        storage = DatabaseStorage(db)
    else:
        storage = B2Storage()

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
                "media_url": f"/media/{img.media_file_id}" if img.media_file_id else f"/media/{img.storage_url}" if img.storage_url else None,
                "processing_status": img.processing_status,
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
        "media_url": f"/media/{image.media_file_id}" if image.media_file_id else f"/media/{image.storage_url}" if image.storage_url else None,
        "file_size": image.file_size,
        "mime_type": image.mime_type,
        "width": image.width,
        "height": image.height,
        "created_at": image.created_at.isoformat(),
        "updated_at": image.updated_at.isoformat(),
        "processing_status": image.processing_status,
        "has_embedding": image.embedding is not None,
        "detected_objects_count": len(image.detected_objects) if image.detected_objects else 0,
        "extracted_texts_count": len(image.extracted_texts) if image.extracted_texts else 0
    }


def _apply_softmax_and_filter(
    scored_items: list,
    score_key: str,
    threshold_pct: float,
    temperature: float = 0.05,
) -> list:
    """Apply threshold filtering then softmax normalization to a sorted list of scored items.
    
    Args:
        scored_items: List of dicts with a 'scores' sub-dict, sorted descending by score_key.
        score_key: The key inside item['scores'] to use (e.g. 'final').
        threshold_pct: Drop items whose score is below top_score * threshold_pct (0.0–1.0).
        temperature: Softmax temperature. Lower = sharper distribution.
    
    Adds 'relevance_score' (float 0–1) and 'relevance_pct' (float 0–100) into each
    item['scores'] dict in-place, and returns the filtered list.
    """
    if not scored_items:
        return scored_items

    top_score = scored_items[0]['scores'][score_key]
    cutoff = top_score * threshold_pct

    # Threshold filtering
    filtered = [item for item in scored_items if item['scores'][score_key] >= cutoff]

    if not filtered:
        return filtered

    # Softmax normalization (with numerical stability via max subtraction)
    raw = np.array([item['scores'][score_key] for item in filtered], dtype=np.float64)
    scaled = raw / temperature
    scaled -= scaled.max()  # numerical stability
    exp_scores = np.exp(scaled)
    softmax = exp_scores / exp_scores.sum()

    for item, sm in zip(filtered, softmax):
        item['scores']['relevance_score'] = round(float(sm), 4)
        item['scores']['relevance_pct'] = round(float(sm) * 100, 1)

    return filtered


@app.get("/search")
async def search_images(
    query: str,
    limit: int = 20,
    clip_weight: float = 0.5,
    object_weight: float = 0.3,
    text_weight: float = 0.2,
    threshold_pct: float = 0.80,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Search images using hybrid approach:
    - CLIP semantic similarity
    - Exact object name matching (YOLO classes)
    - Token overlap for OCR text

    Results below `threshold_pct` of the top score are filtered out.
    Each result includes `relevance_score` (0–1) and `relevance_pct` (0–100)
    computed via softmax normalization over the filtered result set.

    Returns ranked results with individual scores.
    """
    search_start = time.perf_counter()
    logger.info(f"Search query: '{query}'")
    
    # Tokenize query for object and text matching
    query_tokens = set(query.lower().split())
    
    # 1. Encode query text using CLIP
    clip_model = app.state.clip_model
    device = app.state.device
    user_uuid = uuid.UUID(current_user["sub"])
    
    query_text = clip.tokenize([query]).to(device)
    with torch.no_grad():
        query_embedding = clip_model.encode_text(query_text)
        query_embedding = query_embedding / query_embedding.norm(dim=-1, keepdim=True)
    query_embedding_list = query_embedding.squeeze().cpu().numpy().tolist()
    
    # 2. Vector search via pgvector function
    # We ask for a larger limit from vector search to allow re-ranking by objects/text
    vector_search_limit = max(50, limit * 2) 
    
    rpc_query = text("""
        SELECT image_id, image_filename, image_url, similarity
        FROM match_images(
            CAST(:embedding AS vector),
            :threshold,
            :match_limit,
            :user_id
        )
    """)
    
    pg_result = await db.execute(
        rpc_query,
        {
            "embedding": str(query_embedding_list),
            "threshold": 0.1,  # Minimum cosine similarity
            "match_limit": vector_search_limit,
            "user_id": user_uuid
        }
    )
    
    vector_matches = pg_result.mappings().all()
    
    if not vector_matches:
        search_elapsed = time.perf_counter() - search_start
        return {
            "query": query,
            "results": [],
            "total_results": 0,
            "search_time_ms": round(search_elapsed * 1000, 1),
            "weights": {"clip": clip_weight, "object": object_weight, "text": text_weight}
        }
        
    # Map similarity scores
    top_image_ids = [row["image_id"] for row in vector_matches]
    clip_scores = {row["image_id"]: row["similarity"] for row in vector_matches}
    
    # 3. Fetch full images with metadata for the top vector matches
    result = await db.execute(
        select(Image)
        .options(
            selectinload(Image.detected_objects),
            selectinload(Image.extracted_texts)
        )
        .where(Image.id.in_(top_image_ids))
    )
    images = result.scalars().all()
    
    # Collect scores for each image
    image_scores = []
    
    for image in images:
        scores = {
            'clip': clip_scores.get(image.id, 0.0), # Extracted from pgvector
            'object': 0.0,
            'text': 0.0,
            'final': 0.0
        }
        matched_objects = []
        matched_texts = []
        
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

    # Apply threshold filtering and softmax normalization
    image_scores = _apply_softmax_and_filter(image_scores, 'final', threshold_pct)

    # Take top results
    top_results = image_scores[:limit]
    
    search_elapsed = time.perf_counter() - search_start
    logger.success(f"Search completed in {search_elapsed*1000:.1f}ms - found {len(top_results)} results for '{query}'")
    
    return {
        "query": query,
        "results": [
            {
                "image_id": str(item['image'].id),
                "media_url": f"/media/{item['image'].media_file_id}" if item['image'].media_file_id else f"/media/{item['image'].storage_url}" if item['image'].storage_url else None,
                "original_filename": item['image'].original_filename,
                "scores": {
                    "clip": round(item['scores']['clip'], 4),
                    "object": round(item['scores']['object'], 4),
                    "text": round(item['scores']['text'], 4),
                    "final": round(item['scores']['final'], 4),
                    "relevance_score": item['scores'].get('relevance_score', 0.0),
                    "relevance_pct": item['scores'].get('relevance_pct', 0.0)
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
    threshold_pct: float = 0.80,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Search videos using hybrid approach across all frames:
    - CLIP semantic similarity (via pgvector on frames)
    - Exact object name matching (YOLO classes across frames)
    - Token overlap for OCR text (text extracted from frames)

    Results below `threshold_pct` of the top score are filtered out.
    Each result includes `relevance_score` (0–1) and `relevance_pct` (0–100)
    computed via softmax normalization over the filtered result set.

    Each video is scored by aggregating the best scores from its frames.
    Returns ranked results with individual scores and best matching frame info.
    """
    search_start = time.perf_counter()
    logger.info(f"Video search query: '{query}'")
    
    query_tokens = set(query.lower().split())
    clip_model = app.state.clip_model
    device = app.state.device
    user_uuid = uuid.UUID(current_user["sub"])
    
    # 1. Encode query text using CLIP
    query_text = clip.tokenize([query]).to(device)
    with torch.no_grad():
        query_embedding = clip_model.encode_text(query_text)
        query_embedding = query_embedding / query_embedding.norm(dim=-1, keepdim=True)
    query_embedding_list = query_embedding.squeeze().cpu().numpy().tolist()
    
    # 2. Vector search on frames via pgvector
    # Reusing the logic from image search but adapting for frames
    vector_search_limit = max(100, limit * 5) # Need more frames to get enough unique videos
    
    rpc_query = text("""
        SELECT 
            f.video_id,
            f.id as frame_id,
            v.original_filename as video_filename,
            v.media_file_id,
            1 - (e.embedding <=> CAST(:embedding AS vector)) as similarity
        FROM frame_embeddings e
        JOIN video_frames f ON e.frame_id = f.id
        JOIN videos v ON f.video_id = v.id
        WHERE v.user_id = :user_id
          AND v.processing_status = 'completed'
          AND 1 - (e.embedding <=> CAST(:embedding AS vector)) > :threshold
        ORDER BY e.embedding <=> CAST(:embedding AS vector)
        LIMIT :match_limit
    """)
    
    pg_result = await db.execute(
        rpc_query,
        {
            "embedding": str(query_embedding_list),
            "threshold": 0.1,  # Minimum cosine similarity
            "match_limit": vector_search_limit,
            "user_id": user_uuid
        }
    )
    
    vector_matches = pg_result.mappings().all()
    
    if not vector_matches:
        search_elapsed = time.perf_counter() - search_start
        return {
            "query": query,
            "results": [],
            "total_results": 0,
            "search_time_ms": round(search_elapsed * 1000, 1),
            "weights": {"clip": clip_weight, "object": object_weight, "text": text_weight}
        }
    
    # Group results by video and find the best frame per video
    video_best_frames = {}
    video_ids = set()
    
    for row in vector_matches:
        vid_id = row["video_id"]
        video_ids.add(vid_id)
        
        # Only keep the best matching frame per video for the base CLIP score
        if vid_id not in video_best_frames or row['similarity'] > video_best_frames[vid_id]['similarity']:
            video_best_frames[vid_id] = {
                'frame_id': row['frame_id'],
                'similarity': row['similarity'],
                'video_filename': row['video_filename'],
                'media_file_id': row['media_file_id']
            }
            
    # 3. Fetch matched videos with their full data for re-ranking
    videos_query = await db.execute(
        select(Video)
        .options(
            selectinload(Video.frames)
        )
        .where(Video.id.in_(list(video_ids)))
    )
    videos = videos_query.scalars().all()
    
    video_scores = []
    
    for video in videos:
        scores = {
            'clip': video_best_frames[video.id]['similarity'],
            'object': 0.0,
            'text': 0.0,
            'final': 0.0
        }
        best_clip_frame_id = video_best_frames[video.id]['frame_id']
        best_clip_frame = next((f for f in video.frames if f.id == best_clip_frame_id), None)
        
        all_matched_objects = []
        all_matched_texts = []
        
        # Load frame-level detected objects and extracted texts
        frame_ids = [frame.id for frame in video.frames]
        
        if frame_ids:
            # Fetch detected objects for all frames in this video
            obj_result = await db.execute(
                select(FrameDetectedObject)
                .where(FrameDetectedObject.frame_id.in_(frame_ids))
            )
            all_frame_objects = obj_result.scalars().all()
            
            # Fetch extracted texts for all frames in this video
            text_result = await db.execute(
                select(FrameExtractedText)
                .where(FrameExtractedText.frame_id.in_(frame_ids))
            )
            all_frame_texts = text_result.scalars().all()
            
            # Group by frame for efficient scoring
            objects_by_frame = {}
            for obj in all_frame_objects:
                objects_by_frame.setdefault(obj.frame_id, []).append(obj)
                
            texts_by_frame = {}
            for txt in all_frame_texts:
                texts_by_frame.setdefault(txt.frame_id, []).append(txt)
                
            # Score each frame
            for frame in video.frames:
                # Object matching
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
                
                # Text matching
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

    # Apply threshold filtering and softmax normalization
    video_scores = _apply_softmax_and_filter(video_scores, 'final', threshold_pct)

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
                "media_url": f"/media/{item['video'].media_file_id}" if item['video'].media_file_id else f"/media/{item['video'].storage_url}" if item['video'].storage_url else None,
                "duration_seconds": round(item['video'].duration_seconds, 2) if item['video'].duration_seconds else None,
                "frame_count": item['video'].frame_count,
                "total_sampled_frames": item['video'].total_sampled_frames,
                "scores": {
                    "clip": round(item['scores']['clip'], 4),
                    "object": round(item['scores']['object'], 4),
                    "text": round(item['scores']['text'], 4),
                    "final": round(item['scores']['final'], 4),
                    "relevance_score": item['scores'].get('relevance_score', 0.0),
                    "relevance_pct": item['scores'].get('relevance_pct', 0.0)
                },
                "best_matching_frame": {
                    "frame_id": str(item['best_clip_frame'].id),
                    "frame_number": item['best_clip_frame'].frame_number,
                    "timestamp_seconds": round(item['best_clip_frame'].timestamp_seconds, 2),
                    "frames_represented": item['best_clip_frame'].frames_represented,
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
                "total_sampled_frames": video.total_sampled_frames,
                "file_size": video.file_size,
                "processing_status": video.processing_status,
                "media_url": f"/media/{video.media_file_id}" if video.media_file_id else f"/media/{video.storage_url}" if video.storage_url else None,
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
        "media_url": f"/media/{video.media_file_id}" if video.media_file_id else f"/media/{video.storage_url}" if video.storage_url else None,
        "duration_seconds": round(video.duration_seconds, 2) if video.duration_seconds else None,
        "fps": round(video.fps, 2) if video.fps else None,
        "dimensions": {"width": video.width, "height": video.height},
        "frame_count": video.frame_count,
        "total_sampled_frames": video.total_sampled_frames,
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
                "frames_represented": frame.frames_represented,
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
