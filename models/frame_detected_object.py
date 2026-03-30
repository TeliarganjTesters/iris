"""
SQLAlchemy ORM model for YOLO-detected objects in video frames.
"""
import uuid
from datetime import datetime

from sqlalchemy import String, DateTime, Integer, Float, ForeignKey, Index
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class FrameDetectedObject(Base):
    """
    Stores objects detected by YOLO in video frames.
    """
    __tablename__ = "frame_detected_objects"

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

    class_name: Mapped[str] = mapped_column(String(100), nullable=False)
    class_id: Mapped[int] = mapped_column(Integer, nullable=False)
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

    frame: Mapped["VideoFrame"] = relationship("VideoFrame", back_populates="detected_objects")

    __table_args__ = (
        Index("idx_frame_detected_objects_class_name", "class_name"),
        Index("idx_frame_detected_objects_frame_id", "frame_id"),
    )

    def __repr__(self) -> str:
        return f"<FrameDetectedObject(id={self.id}, class={self.class_name}, conf={self.confidence:.2f})>"
