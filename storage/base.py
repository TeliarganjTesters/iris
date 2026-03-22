from abc import ABC, abstractmethod
from typing import Optional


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
        """
        pass
    
    @abstractmethod
    async def get(self, file_id: str) -> Optional[tuple[bytes, str]]:
        """
        Retrieve file content by ID. Used mainly by DatabaseStorage.
        """
        pass

    @abstractmethod
    async def get_url(self, file_id: str) -> Optional[str]:
        """
        Retrieve a URL (like a pre-signed S3 URL) to access the file.
        Returns None if not supported by the backend or file not found.
        """
        pass
    
    @abstractmethod
    async def delete(self, file_id: str) -> bool:
        """
        Delete a file by ID.
        """
        pass
