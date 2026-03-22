"""
SQLAlchemy ORM model for EasyOCR-extracted text in images.
"""
import uuid
from datetime import datetime

from sqlalchemy import String, DateTime, Float, Text, ForeignKey, Index
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class ExtractedText(Base):
    """
    Stores text detected by EasyOCR in images.
    One image can have multiple text regions.
    """
    __tablename__ = "extracted_texts"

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

    # Detected text content
    text: Mapped[str] = mapped_column(Text, nullable=False)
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
    image: Mapped["Image"] = relationship("Image", back_populates="extracted_texts")

    # Index for faster text search
    __table_args__ = (
        Index("idx_extracted_texts_image_id", "image_id"),
    )

    def __repr__(self) -> str:
        return f"<ExtractedText(id={self.id}, text='{self.text[:20]}...', conf={self.confidence:.2f})>"
