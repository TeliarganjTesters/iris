"""Video endpoints: upload, list, detail, frames, frame image, and delete."""

import os
import uuid
import tempfile
from typing import List
from pathlib import Path

import cv2
from fastapi import APIRouter, Body, Depends, File, HTTPException, UploadFile
from fastapi.responses import Response
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from database import get_db
from models import MediaFile, Video, VideoFrame
from auth import get_current_user
from storage import B2Storage
from tasks.video_tasks import process_video
from core.config import ALLOWED_VIDEO_EXTENSIONS, MAX_VIDEO_SIZE

router = APIRouter(tags=["videos"])


@router.post("/upload/video", status_code=202)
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
    Accepts: mp4, mov, avi, mkv, webm, wmv  |  Max size: 50 MB
    """
    logger.info(f"Received video upload request: '{file.filename}'")

    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"File type not allowed. Allowed types: {', '.join(ALLOWED_VIDEO_EXTENSIONS)}"
        )

    content = await file.read()
    if len(content) > MAX_VIDEO_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {MAX_VIDEO_SIZE // (1024*1024)}MB"
        )

    storage = B2Storage()
    storage_key = await storage.save(
        content=content,
        content_type=file.content_type or "video/mp4",
        original_filename=file.filename
    )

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


@router.get("/videos")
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
                "id": str(v.id),
                "filename": v.filename,
                "original_filename": v.original_filename,
                "duration_seconds": round(v.duration_seconds, 2) if v.duration_seconds else None,
                "fps": round(v.fps, 2) if v.fps else None,
                "dimensions": {"width": v.width, "height": v.height},
                "frame_count": v.frame_count,
                "total_sampled_frames": v.total_sampled_frames,
                "file_size": v.file_size,
                "processing_status": v.processing_status,
                "media_url": (
                    f"/media/{v.media_file_id}" if v.media_file_id
                    else f"/media/{v.storage_url}" if v.storage_url else None
                ),
                "thumbnail_url": (
                    f"/media/{v.thumbnail_url}" if v.thumbnail_url else None
                ),
                "created_at": v.created_at.isoformat()
            }
            for v in videos
        ],
        "skip": skip,
        "limit": limit
    }


@router.get("/videos/{video_id}")
async def get_video_details(
    video_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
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

    total_objects = 0
    total_texts = 0
    for frame in video.frames:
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
        "media_url": (
            f"/media/{video.media_file_id}" if video.media_file_id
            else f"/media/{video.storage_url}" if video.storage_url else None
        ),
        "thumbnail_url": (
            f"/media/{video.thumbnail_url}" if video.thumbnail_url else None
        ),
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


@router.get("/videos/{video_id}/frames")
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

    user_uuid = uuid.UUID(current_user["sub"])
    result = await db.execute(select(Video).where(Video.id == video_uuid, Video.user_id == user_uuid))
    video = result.scalar_one_or_none()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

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
                    {"text": t.text, "confidence": round(t.confidence, 3)}
                    for t in (frame.extracted_texts or [])
                ]
            }
            for frame in frames
        ],
        "skip": skip,
        "limit": limit,
        "total_frames": video.frame_count
    }


@router.get("/videos/{video_id}/frames/{frame_id}/image")
async def get_frame_image(
    video_id: str,
    frame_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """Get the raw JPEG image of a specific video frame."""
    try:
        video_uuid = uuid.UUID(video_id)
        frame_uuid = uuid.UUID(frame_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid ID format")

    user_uuid = uuid.UUID(current_user["sub"])
    video_result = await db.execute(
        select(Video).where(Video.id == video_uuid, Video.user_id == user_uuid)
    )
    if video_result.scalar_one_or_none() is None:
        raise HTTPException(status_code=404, detail="Video not found")

    result = await db.execute(
        select(VideoFrame).where(VideoFrame.id == frame_uuid, VideoFrame.video_id == video_uuid)
    )
    frame = result.scalar_one_or_none()
    if not frame:
        raise HTTPException(status_code=404, detail="Frame not found")

    return Response(content=frame.frame_data, media_type="image/jpeg")


async def _delete_video_b2_objects(video: Video, frames: list[VideoFrame]) -> list[str]:
    """
    Delete all B2 objects associated with a video:
    main file, thumbnail, and all frame images.
    Returns a list of keys that failed to delete.
    """
    storage = B2Storage()
    failed_keys: list[str] = []

    # Collect all B2 keys
    keys_to_delete: list[str] = []
    if video.storage_url:
        keys_to_delete.append(video.storage_url)
    if video.thumbnail_url:
        keys_to_delete.append(video.thumbnail_url)
    for frame in frames:
        if frame.storage_key:
            keys_to_delete.append(frame.storage_key)

    for key in keys_to_delete:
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


@router.delete("/videos/{video_id}", status_code=204)
async def delete_video(
    video_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    Delete a video by its Postgres UUID.

    Removes the video file, thumbnail, and all frame images from B2,
    then cascades through Postgres to clean up: frames (and their
    embeddings, detected objects, extracted texts), transcripts, EXIF,
    and any memory-item references.
    """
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

    # 1. Delete B2 objects (best-effort)
    failed = await _delete_video_b2_objects(video, video.frames)
    if failed:
        logger.warning(f"Some B2 keys failed to delete for video {video_id}: {failed}")

    # 2. Clean up MediaFile row if it exists
    if video.media_file_id:
        mf_result = await db.execute(
            select(MediaFile).where(MediaFile.id == video.media_file_id)
        )
        media_file = mf_result.scalar_one_or_none()
        if media_file:
            await db.delete(media_file)

    # 3. Delete the Video row (cascades to all child tables)
    await db.delete(video)
    await db.commit()

    logger.info(f"Successfully deleted video {video_id} from Postgres (all related data cascaded)")
    return None


@router.delete("/videos/bulk", status_code=200)
async def delete_videos_bulk(
    video_ids: List[str] = Body(..., embed=True),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    Bulk-delete videos by Postgres UUIDs.

    Request body: `{"video_ids": ["uuid1", "uuid2", ...]}`

    Returns a summary of successes and failures.
    """
    user_uuid = uuid.UUID(current_user["sub"])
    results: list[dict] = []

    for raw_id in video_ids:
        try:
            video_uuid = uuid.UUID(raw_id)
        except ValueError:
            results.append({"id": raw_id, "status": "error", "detail": "Invalid UUID"})
            continue

        result = await db.execute(
            select(Video)
            .options(selectinload(Video.frames))
            .where(Video.id == video_uuid, Video.user_id == user_uuid)
        )
        video = result.scalar_one_or_none()
        if not video:
            results.append({"id": raw_id, "status": "error", "detail": "Not found"})
            continue

        # B2 cleanup (best-effort)
        failed = await _delete_video_b2_objects(video, video.frames)
        if failed:
            logger.warning(f"B2 partial failure for video {raw_id}: {failed}")

        # MediaFile cleanup
        if video.media_file_id:
            mf_result = await db.execute(
                select(MediaFile).where(MediaFile.id == video.media_file_id)
            )
            media_file = mf_result.scalar_one_or_none()
            if media_file:
                await db.delete(media_file)

        await db.delete(video)
        results.append({"id": raw_id, "status": "deleted"})

    await db.commit()
    for r in results:
        if r["status"] == "deleted":
            logger.info(f"Successfully deleted video {r['id']} from Postgres (all related data cascaded)")

    deleted_count = sum(1 for r in results if r["status"] == "deleted")
    logger.info(f"Bulk-deleted {deleted_count}/{len(video_ids)} videos")

    return {"deleted": deleted_count, "total": len(video_ids), "results": results}
