"""
SQLAlchemy ORM model for curated memories (e.g. "On This Day").
"""
import uuid
from datetime import datetime, date
from typing import Optional, List

from sqlalchemy import String, DateTime, Date, Integer, ForeignKey, Index
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class Memory(Base):
    """
    Represents a curated memory — a collection of media from a past date
    surfaced to the user (e.g. "1 Year Ago Today").
    """
    __tablename__ = "memories"
    __table_args__ = (
        Index("idx_memories_user_id", "user_id"),
        Index("idx_memories_user_date", "user_id", "memory_date"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    # Owner
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Display title, e.g. "People & Dogs", "Outdoor Activity"
    title: Mapped[str] = mapped_column(String(255), nullable=False)

    # The historical date this memory refers to (e.g. 2025-04-01)
    memory_date: Mapped[date] = mapped_column(Date, nullable=False)

    # How many years ago (1, 2, 3 …)
    years_ago: Mapped[int] = mapped_column(Integer, nullable=False)

    # Cover media — one of these will be set
    cover_image_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("images.id", ondelete="SET NULL"),
        nullable=True,
    )
    cover_video_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("videos.id", ondelete="SET NULL"),
        nullable=True,
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )

    # Relationships
    user: Mapped["User"] = relationship("User")
    cover_image: Mapped[Optional["Image"]] = relationship("Image", foreign_keys=[cover_image_id])
    cover_video: Mapped[Optional["Video"]] = relationship("Video", foreign_keys=[cover_video_id])
    items: Mapped[List["MemoryItem"]] = relationship(
        "MemoryItem",
        back_populates="memory",
        cascade="all, delete-orphan",
        order_by="MemoryItem.position",
    )

    def __repr__(self) -> str:
        return f"<Memory(id={self.id}, title={self.title}, date={self.memory_date})>"
