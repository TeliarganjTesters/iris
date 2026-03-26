"""
SQLAlchemy ORM model for detected faces in images.
Each face stores a FaceNet 512-D embedding and links to an Image and a Person.
"""
import uuid
from datetime import datetime
from typing import Optional, List

from sqlalchemy import Float, Integer, DateTime, ForeignKey, Index
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base
from pgvector.sqlalchemy import Vector


class Face(Base):
    """
    Stores individual face instances detected by MTCNN / FaceNet.
    One image can contain many faces; each face belongs to one Person.
    """
    __tablename__ = "faces"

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
    person_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("persons.id", ondelete="SET NULL"),
        nullable=True
    )

    # FaceNet 512-D embedding (pgvector)
    embedding: Mapped[List[float]] = mapped_column(
        Vector(512),
        nullable=False
    )

    # Bounding box (normalized 0-1 relative to image dimensions)
    bbox_x: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_width: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_height: Mapped[float] = mapped_column(Float, nullable=False)

    # Detection metadata
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    face_size: Mapped[int] = mapped_column(
        Integer, nullable=False,
        doc="min(pixel_width, pixel_height) of the detected face crop"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False
    )

    # Relationships
    image: Mapped["Image"] = relationship("Image", back_populates="faces")
    person: Mapped[Optional["Person"]] = relationship("Person", back_populates="faces")

    __table_args__ = (
        Index("idx_faces_person_id", "person_id"),
        Index("idx_faces_image_id", "image_id"),
    )

    def __repr__(self) -> str:
        return f"<Face(id={self.id}, image_id={self.image_id}, person_id={self.person_id})>"
