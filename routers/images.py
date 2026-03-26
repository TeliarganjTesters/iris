"""Image endpoints: upload, list, and detail."""

import uuid
from typing import List
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from database import get_db
from models import Image
from auth import get_current_user
from storage import B2Storage
from tasks.image_tasks import process_image
from core.config import ALLOWED_IMAGE_EXTENSIONS, MAX_IMAGE_SIZE

router = APIRouter(tags=["images"])


@router.post("/upload/image", status_code=202)
async def upload_image(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Upload an image file and enqueue it for ML processing.
    Returns 202 Accepted immediately; processing happens in the background.

    Poll GET /images/{id} to check processing_status.
    Accepts: jpg, jpeg, png, webp, gif  |  Max size: 20 MB
    """
    logger.info(f"Received image upload request: '{file.filename}'")

    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"File type not allowed. Allowed types: {', '.join(ALLOWED_IMAGE_EXTENSIONS)}"
        )

    content = await file.read()
    if len(content) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {MAX_IMAGE_SIZE // (1024*1024)}MB"
        )

    storage = B2Storage()
    storage_key = await storage.save(
        content=content,
        content_type=file.content_type or "application/octet-stream",
        original_filename=file.filename
    )

    unique_filename = f"{uuid.uuid4()}{file_ext}"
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
        "thumbnail_url": None,
        "processing_status": "pending",
        "status_url": f"/images/{image_record.id}",
    }


@router.post("/upload/images/bulk", status_code=202)
async def upload_images_bulk(
    files: List[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """
    Bulk upload multiple image files and enqueue them for ML processing.
    """
    logger.info(f"Received bulk image upload request for {len(files)} files")
    
    responses = []
    storage = B2Storage()
    user_uuid = uuid.UUID(current_user["sub"])
    
    for file in files:
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in ALLOWED_IMAGE_EXTENSIONS:
            responses.append({
                "original_filename": file.filename, 
                "error": f"File type not allowed. Allowed types: {', '.join(ALLOWED_IMAGE_EXTENSIONS)}"
            })
            continue
            
        content = await file.read()
        if len(content) > MAX_IMAGE_SIZE:
            responses.append({
                "original_filename": file.filename, 
                "error": f"File too large. Maximum size: {MAX_IMAGE_SIZE // (1024*1024)}MB"
            })
            continue
            
        try:
            storage_key = await storage.save(
                content=content,
                content_type=file.content_type or "application/octet-stream",
                original_filename=file.filename
            )
            
            unique_filename = f"{uuid.uuid4()}{file_ext}"
            image_record = Image(
                filename=unique_filename,
                original_filename=file.filename,
                user_id=user_uuid,
                media_file_id=None,
                storage_url=storage_key,
                file_size=len(content),
                mime_type=file.content_type,
                processing_status="pending",
            )
            db.add(image_record)
            await db.commit()
            await db.refresh(image_record)
            
            process_image.delay(str(image_record.id))
            logger.info(f"Image '{file.filename}' enqueued for processing (id={image_record.id})")
            
            responses.append({
                "message": "Image uploaded, processing started",
                "id": str(image_record.id),
                "user_id": current_user["sub"],
                "filename": unique_filename,
                "original_filename": file.filename,
                "size_bytes": len(content),
                "media_url": f"/media/{storage_key}",
                "thumbnail_url": None,
                "processing_status": "pending",
                "status_url": f"/images/{image_record.id}",
            })
        except Exception as e:
            logger.error(f"Error processing {file.filename}: {str(e)}")
            responses.append({
                "original_filename": file.filename, 
                "error": "Internal server error during upload"
            })
            
    return {"results": responses}


@router.get("/images")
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
                "media_url": (
                    f"/media/{img.media_file_id}" if img.media_file_id
                    else f"/media/{img.storage_url}" if img.storage_url else None
                ),
                "thumbnail_url": (
                    f"/media/{img.thumbnail_url}" if img.thumbnail_url else None
                ),
                "processing_status": img.processing_status,
                "created_at": img.created_at.isoformat()
            }
            for img in images
        ],
        "skip": skip,
        "limit": limit
    }


@router.get("/images/{image_id}")
async def get_image_details(
    image_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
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
            selectinload(Image.extracted_texts),
            selectinload(Image.faces),
        )
        .where(Image.id == image_uuid, Image.user_id == user_uuid)
    )
    image = result.scalar_one_or_none()
    if not image:
        raise HTTPException(status_code=404, detail="Image not found")

    faces_data = []
    if image.faces:
        for f in image.faces:
            faces_data.append({
                "face_id": str(f.id),
                "person_id": str(f.person_id) if f.person_id else None,
                "bbox": {
                    "x": f.bbox_x,
                    "y": f.bbox_y,
                    "width": f.bbox_width,
                    "height": f.bbox_height,
                },
                "confidence": f.confidence,
                "face_size": f.face_size,
            })

    return {
        "id": str(image.id),
        "filename": image.filename,
        "original_filename": image.original_filename,
        "media_url": (
            f"/media/{image.media_file_id}" if image.media_file_id
            else f"/media/{image.storage_url}" if image.storage_url else None
        ),
        "thumbnail_url": (
            f"/media/{image.thumbnail_url}" if image.thumbnail_url else None
        ),
        "file_size": image.file_size,
        "mime_type": image.mime_type,
        "width": image.width,
        "height": image.height,
        "created_at": image.created_at.isoformat(),
        "updated_at": image.updated_at.isoformat(),
        "processing_status": image.processing_status,
        "has_embedding": image.embedding is not None,
        "detected_objects_count": len(image.detected_objects) if image.detected_objects else 0,
        "extracted_texts_count": len(image.extracted_texts) if image.extracted_texts else 0,
        "faces_count": len(faces_data),
        "faces": faces_data,
    }

