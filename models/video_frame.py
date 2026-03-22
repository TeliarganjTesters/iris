"""
SQLAlchemy ORM model for video frames.
"""
import uuid
from datetime import datetime
from typing import Optional, List

from sqlalchemy import String, DateTime, Integer, Float, ForeignKey, Index
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class VideoFrame(Base):
    """
    Stores individual frames extracted from videos.
    """
    __tablename__ = "video_frames"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )
    video_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("videos.id", ondelete="CASCADE"),
        nullable=False
    )

    frame_number: Mapped[int] = mapped_column(Integer, nullable=False)

    # How many original sampled frames this deduplicated frame represents
    frames_represented: Mapped[int] = mapped_column(Integer, default=1)
    timestamp_seconds: Mapped[float] = mapped_column(Float, nullable=False)

    # Storage reference instead of binary data
    storage_key: Mapped[str] = mapped_column(String(500), nullable=False)
    width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False
    )

    # Relationships
    video: Mapped["Video"] = relationship("Video", back_populates="frames")

    embedding: Mapped[Optional["FrameEmbedding"]] = relationship(
        "FrameEmbedding",
        back_populates="frame",
        uselist=False,
        cascade="all, delete-orphan"
    )

    detected_objects: Mapped[List["FrameDetectedObject"]] = relationship(
        "FrameDetectedObject",
        back_populates="frame",
        cascade="all, delete-orphan"
    )

    extracted_texts: Mapped[List["FrameExtractedText"]] = relationship(
        "FrameExtractedText",
        back_populates="frame",
        cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("idx_video_frames_video_id", "video_id"),
        Index("idx_video_frames_timestamp", "video_id", "timestamp_seconds"),
    )

    def __repr__(self) -> str:
        return f"<VideoFrame(id={self.id}, frame={self.frame_number}, ts={self.timestamp_seconds:.2f}s)>"
