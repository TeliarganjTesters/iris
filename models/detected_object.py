"""
SQLAlchemy ORM model for YOLO-detected objects in images.
"""
import uuid
from datetime import datetime

from sqlalchemy import String, DateTime, Integer, Float, ForeignKey, Index
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class DetectedObject(Base):
    """
    Stores objects detected by YOLO in each image.
    One image can have multiple detected objects.
    """
    __tablename__ = "detected_objects"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )
    image_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("images.id", ondelete="CASCADE"),
        nullable=False
    )

    # Object detection info
    class_name: Mapped[str] = mapped_column(String(100), nullable=False)
    class_id: Mapped[int] = mapped_column(Integer, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)

    # Bounding box coordinates (normalized 0-1)
    bbox_x: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_width: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_height: Mapped[float] = mapped_column(Float, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False
    )

    # Relationship back to image
    image: Mapped["Image"] = relationship("Image", back_populates="detected_objects")

    # Index for faster queries by class name
    __table_args__ = (
        Index("idx_detected_objects_class_name", "class_name"),
        Index("idx_detected_objects_image_id", "image_id"),
    )

    def __repr__(self) -> str:
        return f"<DetectedObject(id={self.id}, class={self.class_name}, conf={self.confidence:.2f})>"
