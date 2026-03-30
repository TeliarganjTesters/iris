"""
SQLAlchemy ORM model for image EXIF metadata.
"""
import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import String, DateTime, Float, ForeignKey, Integer, Index
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class ImageExif(Base):
    """
    Stores EXIF metadata for uploaded images.
    """
    __tablename__ = "image_exif"
    __table_args__ = (
        Index("idx_image_exif_image_id", "image_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )

    # Reference to the image
    image_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("images.id", ondelete="CASCADE"),
        nullable=False,
        unique=True
    )

    # Common EXIF fields extracted for easy querying
    make: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    model: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    datetime_original: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    offset_time: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    subsec_time: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    
    gps_latitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    gps_longitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    software: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    # Photographic Technicals
    orientation: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    pixel_x_dimension: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    pixel_y_dimension: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    iso: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    f_stop: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    shutter_speed: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    focal_length: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Store all original parsed EXIF data
    raw_data: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)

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

    # Relationship back to Image
    image: Mapped["Image"] = relationship("Image", back_populates="exif")

    def __repr__(self) -> str:
        return f"<ImageExif(id={self.id}, image_id={self.image_id})>"
