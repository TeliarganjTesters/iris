"""
SQLAlchemy ORM models for Iris API.
Defines Image metadata and Embedding storage.
"""
import uuid
from datetime import datetime
from typing import Optional, List

from sqlalchemy import String, DateTime, Integer, Float, Text, ForeignKey, Index, LargeBinary
from sqlalchemy.dialects.postgresql import UUID, ARRAY
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class MediaFile(Base):
    """
    Stores binary file data in PostgreSQL.
    Used for images and videos before migrating to cloud storage.
    """
    __tablename__ = "media_files"
    
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )
    data: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    content_type: Mapped[str] = mapped_column(String(100), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_size: Mapped[int] = mapped_column(Integer, nullable=False)
    
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False
    )
    
    def __repr__(self) -> str:
        return f"<MediaFile(id={self.id}, size={self.file_size})>"


class Image(Base):
    """
    Stores metadata for uploaded images.
    """
    __tablename__ = "images"
    
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    
    # Storage reference - can be DB media_file_id or cloud URL
    media_file_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("media_files.id", ondelete="SET NULL"),
        nullable=True
    )
    storage_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    
    file_size: Mapped[int] = mapped_column(Integer, nullable=False)
    mime_type: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    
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
    
    def __repr__(self) -> str:
        return f"<Image(id={self.id}, filename={self.filename})>"


class ImageEmbedding(Base):
    """
    Stores CLIP embeddings for semantic image search.
    Each image has one embedding vector.
    """
    __tablename__ = "image_embeddings"
    
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )
    image_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("images.id", ondelete="CASCADE"),
        unique=True,
        nullable=False
    )
    
    # CLIP embedding vector (typically 512 or 768 dimensions)
    # Stored as array of floats
    embedding: Mapped[List[float]] = mapped_column(
        ARRAY(Float),
        nullable=False
    )
    
    # Model info for tracking which model generated the embedding
    model_name: Mapped[str] = mapped_column(
        String(100),
        default="ViT-B/32",
        nullable=False
    )
    
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False
    )
    
    # Relationship back to image
    image: Mapped["Image"] = relationship("Image", back_populates="embedding")
    
    def __repr__(self) -> str:
        return f"<ImageEmbedding(id={self.id}, image_id={self.image_id})>"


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
    )
    
    def __repr__(self) -> str:
        return f"<DetectedObject(id={self.id}, class={self.class_name}, conf={self.confidence:.2f})>"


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

