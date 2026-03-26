"""
Script to reset database tables.
WARNING: This will delete all data!
Run with: python reset_db.py
"""
import asyncio
from database import engine, Base
from models import (
    MediaFile, Image, ImageEmbedding, DetectedObject, ExtractedText,
    Face, Person,
    Video, VideoFrame, FrameEmbedding, FrameDetectedObject, FrameExtractedText,
    User
)


async def reset_database():
    """Drop all tables and recreate them."""
    print("Dropping all tables...")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    print("Tables dropped.")
    
    print("Creating all tables...")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("Tables created successfully!")
    
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(reset_database())
