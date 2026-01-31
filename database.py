"""
Database connection and session management for Iris API.
Uses async SQLAlchemy with asyncpg driver for PostgreSQL.
"""
import os
from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase

load_dotenv()

# Get connection string and convert to async format
DATABASE_URL = os.getenv("CONN_STR", "").replace(
    "postgresql://", "postgresql+asyncpg://"
)

if not DATABASE_URL:
    raise ValueError("CONN_STR environment variable is not set")

# Create async engine
engine = create_async_engine(
    DATABASE_URL,
    echo=False,  # Set to False in production
    pool_size=5,
    max_overflow=10
)

# Create session factory
async_session = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False
)


class Base(DeclarativeBase):
    """Base class for all ORM models."""
    pass


async def get_db() -> AsyncSession:
    """
    Dependency for getting database sessions.
    Use with FastAPI's Depends().
    """
    async with async_session() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_db():
    """Create all tables in the database."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
