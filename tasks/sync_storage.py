"""
Synchronous storage helper for Celery workers.
Workers can't use the async DatabaseStorage, so this provides
a sync version of the 'get' operation to load media file bytes.
"""
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from models import MediaFile


def get_media_bytes(db: Session, media_file_id: str) -> tuple[bytes, str] | None:
    """
    Load raw file bytes from the media_files table.

    Returns (data, content_type) or None if not found.
    """
    try:
        file_uuid = uuid.UUID(media_file_id)
    except ValueError:
        return None

    result = db.execute(select(MediaFile).where(MediaFile.id == file_uuid))
    media_file = result.scalar_one_or_none()

    if media_file is None:
        return None

    return (media_file.data, media_file.content_type)
