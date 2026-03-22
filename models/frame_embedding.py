"""
SQLAlchemy ORM model for CLIP video frame embeddings.
"""
import uuid
from datetime import datetime
from typing import List

from sqlalchemy import String, DateTime, ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base
from pgvector.sqlalchemy import Vector


class FrameEmbedding(Base):
    """
    Stores CLIP embeddings for video frames.
    """
    __tablename__ = "frame_embeddings"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )
    frame_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("video_frames.id", ondelete="CASCADE"),
        unique=True,
        nullable=False
    )

    embedding: Mapped[List[float]] = mapped_column(
        Vector(512),
        nullable=False
    )

    model_name: Mapped[str] = mapped_column(
        String(100),
        default="ViT-B/32",
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False
    )

    frame: Mapped["VideoFrame"] = relationship("VideoFrame", back_populates="embedding")

    def __repr__(self) -> str:
        return f"<FrameEmbedding(id={self.id}, frame_id={self.frame_id})>"
