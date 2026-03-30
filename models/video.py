"""
SQLAlchemy ORM model for uploaded videos.
"""
import uuid
from datetime import datetime
from typing import Optional, List

from sqlalchemy import String, DateTime, Integer, Float, ForeignKey, Index
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class Video(Base):
    """
    Stores metadata for uploaded videos.
    """
    __tablename__ = "videos"
    __table_args__ = (
        Index("idx_videos_user_id", "user_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)

    # Owner of the video
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True
    )

    # Storage reference
    media_file_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("media_files.id", ondelete="SET NULL"),
        nullable=True
    )
    storage_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    thumbnail_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    # Video metadata
    duration_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    fps: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    frame_count: Mapped[int] = mapped_column(Integer, default=0)
    total_sampled_frames: Mapped[int] = mapped_column(Integer, default=0)
    file_size: Mapped[int] = mapped_column(Integer, nullable=False)
    mime_type: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    # Processing status: 'pending', 'processing', 'completed', 'failed'
    processing_status: Mapped[str] = mapped_column(String(50), default="pending")
    processed_frames: Mapped[int] = mapped_column(Integer, default=0)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False
    )

    # Relationship to user
    user: Mapped[Optional["User"]] = relationship("User", back_populates="videos")

    # Relationship to frames
    frames: Mapped[List["VideoFrame"]] = relationship(
        "VideoFrame",
        back_populates="video",
        cascade="all, delete-orphan"
    )
    
    # Relationship to transcripts
    transcripts: Mapped[List["VideoTranscript"]] = relationship(
        "VideoTranscript",
        back_populates="video",
        cascade="all, delete-orphan"
    )

    # Video metadata/EXIF
    exif: Mapped[Optional["VideoExif"]] = relationship(
        "VideoExif",
        back_populates="video",
        uselist=False,
        cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Video(id={self.id}, filename={self.filename}, frames={self.frame_count})>"
