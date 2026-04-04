"""Image endpoints: upload, list, detail, and delete."""

import uuid
from typing import List
from pathlib import Path

from fastapi import APIRouter, Body, Depends, File, HTTPException, UploadFile
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from database import get_db
from models import Image, MediaFile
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
        "extracted_texts_count": len(image.extracted_texts) if image.extracted_texts else 0
    }


async def _delete_image_b2_objects(image: Image) -> list[str]:
    """
    Delete all B2 objects associated with an image (main file + thumbnail).
    Returns a list of keys that failed to delete.
    """
    storage = B2Storage()
    failed_keys: list[str] = []

    for key in (image.storage_url, image.thumbnail_url):
        if not key:
            continue
        try:
            deleted = await storage.delete(key)
            if deleted:
                logger.info(f"Successfully deleted B2 object: {key}")
            else:
                logger.warning(f"B2 key not found during deletion: {key}")
        except Exception as e:
            logger.error(f"Failed to delete B2 key {key}: {e}")
            failed_keys.append(key)

    return failed_keys


@router.delete("/images/{image_id}", status_code=204)
async def delete_image(
    image_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    Delete an image by its Postgres UUID.

    Removes the file (and thumbnail) from B2, then cascades through Postgres
    to clean up: embedding, detected objects, extracted texts, EXIF,
    duplicate embedding, and any memory-item references.
    """
    try:
        image_uuid = uuid.UUID(image_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image ID format")

    user_uuid = uuid.UUID(current_user["sub"])
    result = await db.execute(
        select(Image).where(Image.id == image_uuid, Image.user_id == user_uuid)
    )
    image = result.scalar_one_or_none()
    if not image:
        raise HTTPException(status_code=404, detail="Image not found")

    # 1. Delete B2 objects (best-effort)
    failed = await _delete_image_b2_objects(image)
    if failed:
        logger.warning(f"Some B2 keys failed to delete for image {image_id}: {failed}")

    # 2. Clean up MediaFile row if it exists
    if image.media_file_id:
        mf_result = await db.execute(
            select(MediaFile).where(MediaFile.id == image.media_file_id)
        )
        media_file = mf_result.scalar_one_or_none()
        if media_file:
            await db.delete(media_file)

    # 3. Delete the Image row (cascades to all child tables)
    await db.delete(image)
    await db.commit()

    logger.info(f"Successfully deleted image {image_id} from Postgres (all related data cascaded)")
    return None


@router.delete("/images/bulk", status_code=200)
async def delete_images_bulk(
    image_ids: List[str] = Body(..., embed=True),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    Bulk-delete images by Postgres UUIDs.

    Request body: `{"image_ids": ["uuid1", "uuid2", ...]}`

    Returns a summary of successes and failures.
    """
    user_uuid = uuid.UUID(current_user["sub"])
    results: list[dict] = []

    for raw_id in image_ids:
        try:
            image_uuid = uuid.UUID(raw_id)
        except ValueError:
            results.append({"id": raw_id, "status": "error", "detail": "Invalid UUID"})
            continue

        result = await db.execute(
            select(Image).where(Image.id == image_uuid, Image.user_id == user_uuid)
        )
        image = result.scalar_one_or_none()
        if not image:
            results.append({"id": raw_id, "status": "error", "detail": "Not found"})
            continue

        # B2 cleanup (best-effort)
        failed = await _delete_image_b2_objects(image)
        if failed:
            logger.warning(f"B2 partial failure for image {raw_id}: {failed}")

        # MediaFile cleanup
        if image.media_file_id:
            mf_result = await db.execute(
                select(MediaFile).where(MediaFile.id == image.media_file_id)
            )
            media_file = mf_result.scalar_one_or_none()
            if media_file:
                await db.delete(media_file)

        await db.delete(image)
        results.append({"id": raw_id, "status": "deleted"})

    await db.commit()
    for r in results:
        if r["status"] == "deleted":
            logger.info(f"Successfully deleted image {r['id']} from Postgres (all related data cascaded)")

    deleted_count = sum(1 for r in results if r["status"] == "deleted")
    logger.info(f"Bulk-deleted {deleted_count}/{len(image_ids)} images")

    return {"deleted": deleted_count, "total": len(image_ids), "results": results}
