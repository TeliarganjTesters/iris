"""
File storage backend interfaces and implementations.
Re-exports StorageBackend, DatabaseStorage, and B2Storage for backward-compatible imports.
"""
from storage.base import StorageBackend
from storage.database import DatabaseStorage
from storage.b2 import B2Storage

__all__ = [
    "StorageBackend",
    "DatabaseStorage",
    "B2Storage"
]
