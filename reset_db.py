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

        # Recreate the match_images function (lost when schema is dropped)
        await conn.execute(text("""
            create or replace function match_images (
              query_embedding vector(512),
              match_threshold float,
              match_count int,
              p_user_id uuid
            )
            returns table (
              id uuid,
              image_id uuid,
              image_filename varchar,
              image_url text,
              similarity float
            )
            language plpgsql
            stable
            as $$
            begin
              return query
              select
                e.id,
                e.image_id,
                i.filename as image_filename,
                i.storage_url::text as image_url,
                (1 - (e.embedding <=> query_embedding))::float as similarity
              from image_embeddings e
              join images i on e.image_id = i.id
              where i.user_id = p_user_id
                and (e.embedding <=> query_embedding) < (1 - match_threshold)
              order by e.embedding <=> query_embedding
              limit match_count;
            end;
            $$;
        """))
    print("Tables and functions created successfully!")

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(reset_database())

