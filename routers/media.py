"""Media endpoints: serve and delete media files by ID or B2 storage key."""

import uuid

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response, RedirectResponse
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from auth import get_current_user
from storage import DatabaseStorage, B2Storage

router = APIRouter(tags=["media"])


def _parse_media_id(media_id: str) -> bool:
    """Return True if media_id looks like a UUID, False if it is a B2 storage key."""
    try:
        if len(media_id) == 36:
            uuid.UUID(media_id)
            return True
    except ValueError:
        pass
    return False


@router.get("/media/{media_id:path}")
async def get_media(media_id: str, db: AsyncSession = Depends(get_db)):
    """
    Retrieve a media file by ID or Storage Key.
    Returns a redirect to a presigned URL if B2 is enabled, else raw file content.
    """
    if _parse_media_id(media_id):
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


@router.delete("/media/{media_id:path}")
async def delete_media(
    media_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """Delete a media file by ID or B2 path."""
    storage = DatabaseStorage(db) if _parse_media_id(media_id) else B2Storage()
    deleted = await storage.delete(media_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Media file not found")
    return {"message": "Media file deleted successfully", "id": media_id}
