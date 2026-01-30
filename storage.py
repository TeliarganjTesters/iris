"""
Storage abstraction layer for Iris API.
Provides a base class for storage backends with a PostgreSQL implementation.
Designed for easy migration to cloud storage (Supabase Storage, S3, etc.)
"""
import uuid
from abc import ABC, abstractmethod
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from models import MediaFile


class StorageBackend(ABC):
    """Abstract base class for file storage backends."""
    
    @abstractmethod
    async def save(
        self,
        content: bytes,
        content_type: str,
        original_filename: str
    ) -> str:
        """
        Save file content and return a unique identifier/URL.
        
        Args:
            content: The binary file content
            content_type: MIME type of the file
            original_filename: Original name of the uploaded file
            
        Returns:
            A unique identifier or URL for retrieving the file
        """
        pass
    
    @abstractmethod
    async def get(self, file_id: str) -> Optional[tuple[bytes, str]]:
        """
        Retrieve file content by ID.
        
        Args:
            file_id: The unique identifier for the file
            
        Returns:
            Tuple of (content bytes, content_type) or None if not found
        """
        pass
    
    @abstractmethod
    async def delete(self, file_id: str) -> bool:
        """
        Delete a file by ID.
        
        Args:
            file_id: The unique identifier for the file
            
        Returns:
            True if deleted, False if not found
        """
        pass


class DatabaseStorage(StorageBackend):
    """
    PostgreSQL-based file storage using BYTEA columns.
    Good for prototyping and small-scale deployments.
    """
    
    def __init__(self, db: AsyncSession):
        self.db = db
    
    async def save(
        self,
        content: bytes,
        content_type: str,
        original_filename: str
    ) -> str:
        """Save file to PostgreSQL and return the UUID."""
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
        """Retrieve file from PostgreSQL by UUID."""
        try:
            file_uuid = uuid.UUID(file_id)
        except ValueError:
            return None
        
        result = await self.db.execute(
            select(MediaFile).where(MediaFile.id == file_uuid)
        )
        media_file = result.scalar_one_or_none()
        
        if media_file is None:
            return None
        
        return (media_file.data, media_file.content_type)
    
    async def delete(self, file_id: str) -> bool:
        """Delete file from PostgreSQL by UUID."""
        try:
            file_uuid = uuid.UUID(file_id)
        except ValueError:
            return False
        
        result = await self.db.execute(
            select(MediaFile).where(MediaFile.id == file_uuid)
        )
        media_file = result.scalar_one_or_none()
        
        if media_file is None:
            return False
        
        await self.db.delete(media_file)
        await self.db.commit()
        return True


# Future implementations:
# class SupabaseStorage(StorageBackend):
#     """Supabase Storage backend for production use."""
#     pass

# class S3Storage(StorageBackend):
#     """AWS S3 backend for production use."""
#     pass
