"""
SQLAlchemy ORM model for EfficientNet-B0 duplicate detection embeddings.
Separate from CLIP embeddings (used for search) — these are optimised
for image-to-image visual similarity.
"""
import uuid
from datetime import datetime
from typing import List

from sqlalchemy import String, DateTime, ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base
from pgvector.sqlalchemy import Vector


class DuplicateEmbedding(Base):
    """
    Stores EfficientNet-B0 embeddings for duplicate / near-duplicate detection.
    Each image has at most one 1280-dimensional feature vector.
    """
    __tablename__ = "duplicate_embeddings"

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

    # EfficientNet-B0 feature vector (1280 dimensions, L2-normalised)
    embedding: Mapped[List[float]] = mapped_column(
        Vector(1280),
        nullable=False
    )

    model_name: Mapped[str] = mapped_column(
        String(100),
        default="EfficientNet-B0",
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False
    )

    # Relationship back to image
    image: Mapped["Image"] = relationship("Image", back_populates="duplicate_embedding")

    def __repr__(self) -> str:
        return f"<DuplicateEmbedding(id={self.id}, image_id={self.image_id})>"
