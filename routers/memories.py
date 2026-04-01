"""
Memories API router — surfaces curated "On This Day" memories.
"""
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from database import get_db
from auth import get_current_user
from models import Image, Video, Memory, MemoryItem
from schemas.memory import (
    MemoryMediaItem,
    MemoryCover,
    MemoryResponse,
    MemoriesListResponse,
)
from tasks.memory_tasks import generate_memories_for_user

router = APIRouter(tags=["memories"])


# ── Helpers ─────────────────────────────────────────────────────────

def _build_media_url(storage_url: Optional[str], media_file_id=None) -> Optional[str]:
    if media_file_id:
        return f"/media/{media_file_id}"
    if storage_url:
        return f"/media/{storage_url}"
    return None


def _build_thumbnail_url(thumbnail_url: Optional[str]) -> Optional[str]:
    if thumbnail_url:
        return f"/media/{thumbnail_url}"
    return None


def _compute_aspect_ratio(width: Optional[int], height: Optional[int]) -> Optional[float]:
    if width and height and height > 0:
        return round(width / height, 3)
    return None


def _cover_from_record(record, media_type: str) -> MemoryCover:
    """Build a MemoryCover from an Image or Video record."""
    return MemoryCover(
        id=str(record.id),
        type=media_type,
        media_url=_build_media_url(record.storage_url, record.media_file_id),
        thumbnail_url=_build_thumbnail_url(record.thumbnail_url),
        width=record.width,
        height=record.height,
        aspect_ratio=_compute_aspect_ratio(record.width, record.height),
    )


async def _build_memory_response(
    db: AsyncSession, memory: Memory
) -> MemoryResponse:
    """Convert a Memory ORM object + its items into a MemoryResponse."""
    # Build cover
    cover = None
    if memory.cover_image_id:
        result = await db.execute(select(Image).where(Image.id == memory.cover_image_id))
        cover_img = result.scalar_one_or_none()
        if cover_img:
            cover = _cover_from_record(cover_img, "image")
    elif memory.cover_video_id:
        result = await db.execute(select(Video).where(Video.id == memory.cover_video_id))
        cover_vid = result.scalar_one_or_none()
        if cover_vid:
            cover = _cover_from_record(cover_vid, "video")

    # Build items
    items = []
    for mi in memory.items:
        if mi.image_id:
            result = await db.execute(
                select(Image).options(selectinload(Image.exif)).where(Image.id == mi.image_id)
            )
            img = result.scalar_one_or_none()
            if img:
                exif_dt = img.exif.datetime_original if img.exif and img.exif.datetime_original else None
                items.append(MemoryMediaItem(
                    id=str(img.id),
                    type="image",
                    media_url=_build_media_url(img.storage_url, img.media_file_id),
                    thumbnail_url=_build_thumbnail_url(img.thumbnail_url),
                    width=img.width,
                    height=img.height,
                    aspect_ratio=_compute_aspect_ratio(img.width, img.height),
                    interest_score=mi.interest_score,
                    captured_at=exif_dt.isoformat() if exif_dt else img.created_at.isoformat(),
                    duration_seconds=None,
                ))
        elif mi.video_id:
            result = await db.execute(
                select(Video).options(selectinload(Video.exif)).where(Video.id == mi.video_id)
            )
            vid = result.scalar_one_or_none()
            if vid:
                exif_ct = vid.exif.creation_time if vid.exif and vid.exif.creation_time else None
                items.append(MemoryMediaItem(
                    id=str(vid.id),
                    type="video",
                    media_url=_build_media_url(vid.storage_url, vid.media_file_id),
                    thumbnail_url=_build_thumbnail_url(vid.thumbnail_url),
                    width=vid.width,
                    height=vid.height,
                    aspect_ratio=_compute_aspect_ratio(vid.width, vid.height),
                    interest_score=mi.interest_score,
                    captured_at=exif_ct.isoformat() if exif_ct else vid.created_at.isoformat(),
                    duration_seconds=round(vid.duration_seconds, 2) if vid.duration_seconds else None,
                ))

    return MemoryResponse(
        id=str(memory.id),
        title=memory.title,
        memory_date=memory.memory_date,
        years_ago=memory.years_ago,
        cover=cover,
        items=items,
        item_count=len(items),
    )


# ── Endpoints ───────────────────────────────────────────────────────

@router.get("/memories/today", response_model=MemoriesListResponse)
async def get_todays_memories(
    debug_use_today: bool = Query(
        False,
        description="⚠️ TESTING ONLY: Use today's photos instead of requiring media from prior years.",
    ),
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    Get "On This Day" memories for the authenticated user.

    Returns curated media from the same day & month in previous years,
    ranked by object-of-interest score and grouped into events.
    If no pre-generated memories exist, they are computed on-the-fly.

    Pass `debug_use_today=true` to test with today's photos.
    """
    user_uuid = uuid.UUID(current_user["sub"])

    memories = await generate_memories_for_user(
        db, user_uuid, debug_use_today=debug_use_today
    )

    responses = []
    for memory in memories:
        resp = await _build_memory_response(db, memory)
        responses.append(resp)

    logger.info(
        f"[Memories] Returning {len(responses)} memories for user={current_user['sub']}"
    )

    return MemoriesListResponse(
        memories=responses,
        total_memories=len(responses),
    )


@router.get("/memories/{memory_id}", response_model=MemoryResponse)
async def get_memory_detail(
    memory_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    Get a specific memory by ID with its full media list.
    """
    user_uuid = uuid.UUID(current_user["sub"])

    try:
        mid = uuid.UUID(memory_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid memory ID format.")

    result = await db.execute(
        select(Memory)
        .options(selectinload(Memory.items))
        .where(Memory.id == mid, Memory.user_id == user_uuid)
    )
    memory = result.scalar_one_or_none()

    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found.")

    return await _build_memory_response(db, memory)
