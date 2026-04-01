"""
Script to reset database tables.
WARNING: This will delete all data!
Run with: python reset_db.py
"""
import asyncio
from sqlalchemy import text
from database import engine, Base
from models import (
    MediaFile, Image, ImageEmbedding, DuplicateEmbedding,
    DetectedObject, ExtractedText,
    Video, VideoFrame, FrameEmbedding, FrameDetectedObject, FrameExtractedText,
    User
)


async def reset_database():
    """Drop all tables and recreate them."""
    print("Dropping all tables (CASCADE)...")
    async with engine.begin() as conn:
        # Use CASCADE to handle foreign-key dependencies from tables
        # not managed by SQLAlchemy (e.g. 'faces').
        await conn.execute(text("DROP SCHEMA public CASCADE"))
        await conn.execute(text("CREATE SCHEMA public"))
        await conn.execute(text("GRANT ALL ON SCHEMA public TO public"))
    print("Tables dropped.")

    print("Creating all tables...")
    async with engine.begin() as conn:
        # Re-enable pgvector extension (dropped with schema)
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        await conn.run_sync(Base.metadata.create_all)
    print("Tables created successfully!")

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(reset_database())

