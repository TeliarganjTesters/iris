"""
SQLAlchemy ORM model for storing faster-whisper transcription segments.
"""
import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import String, Float, DateTime, ForeignKey, Text, Index
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class VideoTranscript(Base):
    """
    Stores timestamped text segments transcribed from a video.
    """
    __tablename__ = "video_transcripts"
    __table_args__ = (
        Index("idx_video_transcripts_video_id", "video_id"),
    )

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
    
    start_time: Mapped[float] = mapped_column(Float, nullable=False)
    end_time: Mapped[float] = mapped_column(Float, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    
    # Store language detected or processed, if useful later
    language: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False
    )

    # Relationship to video
    video: Mapped["Video"] = relationship("Video", back_populates="transcripts")

    def __repr__(self) -> str:
        return f"<VideoTranscript(video_id={self.video_id}, start={self.start_time:.2f}, end={self.end_time:.2f})>"
