"""General utility endpoints: health check, root, and database test."""

from fastapi import APIRouter, Depends, HTTPException
import uuid

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from database import get_db
from models import Image, Video
from auth import get_current_user

router = APIRouter(tags=["general"])


@router.get("/health")
async def health_check():
    """Health check endpoint to verify the API is running."""
    return {"status": "healthy", "message": "Iris API is up and running"}


@router.get("/")
async def root(current_user: dict = Depends(get_current_user)):
    """Root endpoint with API information."""
    return {
        "name": "Iris API",
        "version": "0.2.0",
        "docs": "/docs"
    }


@router.get("/db-test")
async def test_database(
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """Test database connection."""
    try:
        result = await db.execute(select(1))
        return {"status": "connected", "result": result.scalar()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database connection failed: {str(e)}")


@router.get("/stats")
async def get_user_stats(
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """Get total number of images and videos for the current user."""
    user_uuid = uuid.UUID(current_user["sub"])
    
    # Count images
    image_count_result = await db.execute(
        select(func.count())
        .select_from(Image)
        .where(Image.user_id == user_uuid)
    )
    total_images = image_count_result.scalar() or 0
    
    # Count videos
    video_count_result = await db.execute(
        select(func.count())
        .select_from(Video)
        .where(Video.user_id == user_uuid)
    )
    total_videos = video_count_result.scalar() or 0
    
    return {
        "total_images": total_images,
        "total_videos": total_videos,
        "total_media": total_images + total_videos
    }
