import uuid
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from models import MediaFile
from storage.base import StorageBackend


class DatabaseStorage(StorageBackend):
    """
    PostgreSQL-based file storage using BYTEA columns.
    """
    
    def __init__(self, db: AsyncSession):
        self.db = db
    
    async def save(self, content: bytes, content_type: str, original_filename: str) -> str:
        media_file = MediaFile(
            data=content,
            content_type=content_type,
            original_filename=original_filename,
            file_size=len(content)
        )
        self.db.add(media_file)
        await self.db.commit()
        await self.db.refresh(media_file)
        return str(media_file.id)
    
    async def get(self, file_id: str) -> Optional[tuple[bytes, str]]:
        try:
            file_uuid = uuid.UUID(file_id)
        except ValueError:
            return None
        
        result = await self.db.execute(select(MediaFile).where(MediaFile.id == file_uuid))
        media_file = result.scalar_one_or_none()
        
        if media_file is None:
            return None
        return (media_file.data, media_file.content_type)
    
    async def get_url(self, file_id: str) -> Optional[str]:
        # Database storage doesn't provide direct external URLs
        return None

    async def delete(self, file_id: str) -> bool:
        try:
            file_uuid = uuid.UUID(file_id)
        except ValueError:
            return False
        
        result = await self.db.execute(select(MediaFile).where(MediaFile.id == file_uuid))
        media_file = result.scalar_one_or_none()
        
        if media_file is None:
            return False
        
        await self.db.delete(media_file)
        await self.db.commit()
        return True
