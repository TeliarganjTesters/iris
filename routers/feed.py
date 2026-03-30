"""Feed endpoint: unified media feed (images + videos) for homepage."""

import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from sqlalchemy.orm import selectinload

from database import get_db
from models import Image, Video
from models.image_exif import ImageExif
from models.video_exif import VideoExif
from auth import get_current_user

router = APIRouter(tags=["feed"])


def _build_media_url(storage_url: Optional[str], media_file_id=None) -> Optional[str]:
    """Build the media URL from storage_url or media_file_id."""
    if media_file_id:
        return f"/media/{media_file_id}"
    if storage_url:
        return f"/media/{storage_url}"
    return None


def _build_thumbnail_url(thumbnail_url: Optional[str]) -> Optional[str]:
    """Build the thumbnail URL."""
    if thumbnail_url:
        return f"/media/{thumbnail_url}"
    return None


def _compute_aspect_ratio(width: Optional[int], height: Optional[int]) -> Optional[float]:
    """Compute aspect ratio as width/height, rounded to 3 decimals."""
    if width and height and height > 0:
        return round(width / height, 3)
    return None


def _image_to_feed_item(image: Image, exif_datetime: Optional[datetime] = None) -> dict:
    """Convert an Image ORM object to a feed item dict."""
    return {
        "id": str(image.id),
        "type": "image",
        "is_video": False,
        "media_url": _build_media_url(image.storage_url, image.media_file_id),
        "thumbnail_url": _build_thumbnail_url(image.thumbnail_url),
        "width": image.width,
        "height": image.height,
        "aspect_ratio": _compute_aspect_ratio(image.width, image.height),
        "file_size": image.file_size,
        "mime_type": image.mime_type,
        "original_filename": image.original_filename,
        "created_at": image.created_at.isoformat(),
        "captured_at": exif_datetime.isoformat() if exif_datetime else None,
        "duration_seconds": None,
        "processing_status": image.processing_status,
    }


def _video_to_feed_item(video: Video, exif_creation_time: Optional[datetime] = None) -> dict:
    """Convert a Video ORM object to a feed item dict."""
    return {
        "id": str(video.id),
        "type": "video",
        "is_video": True,
        "media_url": _build_media_url(video.storage_url, video.media_file_id),
        "thumbnail_url": _build_thumbnail_url(video.thumbnail_url),
        "width": video.width,
        "height": video.height,
        "aspect_ratio": _compute_aspect_ratio(video.width, video.height),
        "file_size": video.file_size,
        "mime_type": video.mime_type,
        "original_filename": video.original_filename,
        "created_at": video.created_at.isoformat(),
        "captured_at": exif_creation_time.isoformat() if exif_creation_time else None,
        "duration_seconds": round(video.duration_seconds, 2) if video.duration_seconds else None,
        "processing_status": video.processing_status,
    }


@router.get("/feed")
async def get_feed(
    cursor: Optional[str] = Query(
        None,
        description="ISO 8601 datetime cursor — fetch items older than this. Omit for the first page.",
    ),
    limit: int = Query(50, ge=1, le=100, description="Items per page (1–100)."),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    Unified media feed: returns the user's photos and videos in a single
    reverse-chronological stream, designed for a Google Photos-style homepage.

    Uses cursor-based pagination for stability under concurrent uploads.
    Only returns items with processing_status = 'completed'.
    """
    user_uuid = uuid.UUID(current_user["sub"])

    # Parse cursor
    cursor_dt: Optional[datetime] = None
    if cursor:
        try:
            cursor_dt = datetime.fromisoformat(cursor)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid cursor format. Expected ISO 8601 datetime.",
            )

    # ── Fetch images (all completed, cursor applied in Python) ──
    image_query = (
        select(Image)
        .options(selectinload(Image.exif))
        .where(
            Image.user_id == user_uuid,
            Image.processing_status == "completed",
        )
        .order_by(Image.created_at.desc())
    )
    image_result = await db.execute(image_query)
    images = image_result.scalars().all()

    # ── Fetch videos (all completed, cursor applied in Python) ──
    video_query = (
        select(Video)
        .options(selectinload(Video.exif))
        .where(
            Video.user_id == user_uuid,
            Video.processing_status == "completed",
        )
        .order_by(Video.created_at.desc())
    )
    video_result = await db.execute(video_query)
    videos = video_result.scalars().all()

    # ── Merge and compute effective datetime ─────────────────────
    # effective_dt = captured_at (EXIF) if available, else created_at
    feed_items = []
    for img in images:
        exif_dt = img.exif.datetime_original if img.exif else None
        effective_dt = exif_dt if exif_dt else img.created_at
        feed_items.append((_image_to_feed_item(img, exif_dt), effective_dt))

    for vid in videos:
        exif_ct = vid.exif.creation_time if vid.exif else None
        effective_dt = exif_ct if exif_ct else vid.created_at
        feed_items.append((_video_to_feed_item(vid, exif_ct), effective_dt))

    # Sort by effective datetime descending
    feed_items.sort(key=lambda x: x[1], reverse=True)

    # Apply cursor filter (items older than cursor)
    if cursor_dt:
        feed_items = [(item, dt) for item, dt in feed_items if dt < cursor_dt]

    # Take only `limit` items
    feed_items = feed_items[:limit]

    # ── Pagination cursor ────────────────────────────────────────
    has_more = len(feed_items) == limit
    next_cursor = None
    if has_more and feed_items:
        # Cursor is the effective_dt of the last item
        next_cursor = feed_items[-1][1].isoformat()

    # ── Total counts ─────────────────────────────────────────────
    image_count_result = await db.execute(
        select(func.count())
        .select_from(Image)
        .where(
            Image.user_id == user_uuid,
            Image.processing_status == "completed",
        )
    )
    total_images = image_count_result.scalar() or 0

    video_count_result = await db.execute(
        select(func.count())
        .select_from(Video)
        .where(
            Video.user_id == user_uuid,
            Video.processing_status == "completed",
        )
    )
    total_videos = video_count_result.scalar() or 0

    logger.info(
        f"Feed request: user={current_user['sub']}, "
        f"cursor={cursor}, limit={limit}, "
        f"returned={len(feed_items)} items"
    )

    return {
        "items": [item for item, _ in feed_items],
        "next_cursor": next_cursor,
        "has_more": has_more,
        "total_images": total_images,
        "total_videos": total_videos,
        "total_count": total_images + total_videos,
    }
