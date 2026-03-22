"""
SQLAlchemy ORM model for EasyOCR-extracted text in video frames.
"""
import uuid
from datetime import datetime

from sqlalchemy import String, DateTime, Float, Text, ForeignKey, Index
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class FrameExtractedText(Base):
    """
    Stores text extracted by EasyOCR from video frames.
    """
    __tablename__ = "frame_extracted_texts"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )
    frame_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("video_frames.id", ondelete="CASCADE"),
        nullable=False
    )

    text: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)

    bbox_x: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_width: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_height: Mapped[float] = mapped_column(Float, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False
    )

    frame: Mapped["VideoFrame"] = relationship("VideoFrame", back_populates="extracted_texts")

    __table_args__ = (
        Index("idx_frame_extracted_texts_frame_id", "frame_id"),
    )

    def __repr__(self) -> str:
        return f"<FrameExtractedText(id={self.id}, text='{self.text[:20]}...', conf={self.confidence:.2f})>"
