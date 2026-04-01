"""Pydantic response schemas for duplicate detection endpoints."""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel


class DuplicateImageItem(BaseModel):
    """A single image within a duplicate cluster."""
    id: str
    original_filename: str
    media_url: Optional[str] = None
    thumbnail_url: Optional[str] = None
    file_size: int
    created_at: Optional[str] = None


class DuplicateCluster(BaseModel):
    """A group of duplicate or visually similar images."""
    cluster_id: int
    type: str  # "exact_duplicate" or "visually_similar"
    similarity_score: Optional[float] = None  # only for visually_similar
    count: int
    images: List[DuplicateImageItem]


class DuplicateScanResponse(BaseModel):
    """Full response for GET /duplicates."""
    status: str  # "completed", "processing", "failed"
    threshold: Optional[float] = None
    scanned_at: Optional[str] = None
    scan_time_ms: Optional[float] = None
    total_images_scanned: Optional[int] = None
    clusters: Optional[List[DuplicateCluster]] = None
    total_clusters: Optional[int] = None
    total_redundant_images: Optional[int] = None
    error: Optional[str] = None


class DuplicateScanTrigger(BaseModel):
    """Response for POST /duplicates/scan."""
    message: str
    task_id: str
