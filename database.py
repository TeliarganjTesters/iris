"""
Database connection and session management for Iris API.
Uses async SQLAlchemy with asyncpg driver for PostgreSQL.
"""
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase, sessionmaker

load_dotenv()

# Raw connection string from env
_CONN_STR = os.getenv("CONN_STR", "")

if not _CONN_STR:
    raise ValueError("CONN_STR environment variable is not set")

# --- Async engine (for FastAPI) ---
DATABASE_URL = _CONN_STR.replace("postgresql://", "postgresql+asyncpg://")

engine = create_async_engine(
    DATABASE_URL,
    echo=False,
    pool_size=5,
    max_overflow=10
)

async_session = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False
)

# --- Sync engine (for Celery workers) ---
sync_engine = create_engine(
    _CONN_STR,
    echo=False,
    pool_size=5,
    max_overflow=10
)

SyncSession = sessionmaker(bind=sync_engine)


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
