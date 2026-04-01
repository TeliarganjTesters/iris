"""
Pydantic response schemas for the Memories API.
"""
from datetime import date, datetime
from typing import Optional, List
from pydantic import BaseModel


class MemoryMediaItem(BaseModel):
    """A single image or video within a memory."""
    id: str
    type: str  # "image" or "video"
    media_url: Optional[str] = None
    thumbnail_url: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    aspect_ratio: Optional[float] = None
    interest_score: float = 0.0
    captured_at: Optional[str] = None
    duration_seconds: Optional[float] = None


class MemoryCover(BaseModel):
    """Cover media for a memory card."""
    id: str
    type: str
    media_url: Optional[str] = None
    thumbnail_url: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    aspect_ratio: Optional[float] = None


class MemoryResponse(BaseModel):
    """A single curated memory (an event cluster)."""
    id: str
    title: str
    memory_date: date
    years_ago: int
    cover: Optional[MemoryCover] = None
    items: List[MemoryMediaItem]
    item_count: int


class MemoriesListResponse(BaseModel):
    """Top-level response for GET /memories/today."""
    memories: List[MemoryResponse]
    total_memories: int
