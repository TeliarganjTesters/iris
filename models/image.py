"""
SQLAlchemy ORM model for uploaded images.
"""
import uuid
from datetime import datetime
from typing import Optional, List

from sqlalchemy import String, DateTime, Integer, ForeignKey, Index
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class Image(Base):
    """
    Stores metadata for uploaded images.
    """
    __tablename__ = "images"
    __table_args__ = (
        Index("idx_images_user_id", "user_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)

    # Owner of the image
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True
    )

    # Storage reference - can be DB media_file_id or cloud URL
    media_file_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("media_files.id", ondelete="SET NULL"),
        nullable=True
    )
    storage_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    thumbnail_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    file_size: Mapped[int] = mapped_column(Integer, nullable=False)
    mime_type: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # SHA-256 hash for exact duplicate detection (computed during upload processing)
    sha256_hash: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True
    )

    # Processing status: 'pending', 'processing', 'completed', 'failed'
    processing_status: Mapped[str] = mapped_column(String(50), default="pending")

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
    user: Mapped[Optional["User"]] = relationship("User", back_populates="images")

    # Relationship to embeddings
    embedding: Mapped[Optional["ImageEmbedding"]] = relationship(
        "ImageEmbedding",
        back_populates="image",
        uselist=False,
        cascade="all, delete-orphan"
    )

    # Detected objects from YOLO
    detected_objects: Mapped[List["DetectedObject"]] = relationship(
        "DetectedObject",
        back_populates="image",
        cascade="all, delete-orphan"
    )

    # Extracted text from EasyOCR
    extracted_texts: Mapped[List["ExtractedText"]] = relationship(
        "ExtractedText",
        back_populates="image",
        cascade="all, delete-orphan"
    )

    # Image EXIF metadata
    exif: Mapped[Optional["ImageExif"]] = relationship(
        "ImageExif",
        back_populates="image",
        uselist=False,
        cascade="all, delete-orphan"
    )

    # EfficientNet embedding for duplicate detection
    duplicate_embedding: Mapped[Optional["DuplicateEmbedding"]] = relationship(
        "DuplicateEmbedding",
        back_populates="image",
        uselist=False,
        cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Image(id={self.id}, filename={self.filename})>"

