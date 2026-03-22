"""
SQLAlchemy ORM model for CLIP image embeddings.
"""
import uuid
from datetime import datetime
from typing import List

from sqlalchemy import String, DateTime, ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base
from pgvector.sqlalchemy import Vector


class ImageEmbedding(Base):
    """
    Stores CLIP embeddings for semantic image search.
    Each image has one embedding vector.
    """
    __tablename__ = "image_embeddings"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )
    image_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("images.id", ondelete="CASCADE"),
        unique=True,
        nullable=False
    )

    # CLIP embedding vector (typically 512 or 768 dimensions)
    # Stored as pgvector Vector type
    embedding: Mapped[List[float]] = mapped_column(
        Vector(512),
        nullable=False
    )

    # Model info for tracking which model generated the embedding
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

    # Relationship back to image
    image: Mapped["Image"] = relationship("Image", back_populates="embedding")

    def __repr__(self) -> str:
        return f"<ImageEmbedding(id={self.id}, image_id={self.image_id})>"
