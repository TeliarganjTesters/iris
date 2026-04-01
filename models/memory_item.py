"""
SQLAlchemy ORM model for individual items within a Memory.
"""
import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, Integer, Float, ForeignKey, Index
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class MemoryItem(Base):
    """
    Links a single image or video to a Memory, with its computed
    interest score and display position.
    """
    __tablename__ = "memory_items"
    __table_args__ = (
        Index("idx_memory_items_memory_id", "memory_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    memory_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("memories.id", ondelete="CASCADE"),
        nullable=False,
    )

    # One of these will be set
    image_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("images.id", ondelete="CASCADE"),
        nullable=True,
    )
    video_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("videos.id", ondelete="CASCADE"),
        nullable=True,
    )

    # Computed interest score from YOLO detections
    interest_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    # Display order within the memory (0-based)
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )

    # Relationships
    memory: Mapped["Memory"] = relationship("Memory", back_populates="items")
    image: Mapped[Optional["Image"]] = relationship("Image")
    video: Mapped[Optional["Video"]] = relationship("Video")

    def __repr__(self) -> str:
        media = f"image={self.image_id}" if self.image_id else f"video={self.video_id}"
        return f"<MemoryItem(id={self.id}, {media}, score={self.interest_score:.2f})>"
