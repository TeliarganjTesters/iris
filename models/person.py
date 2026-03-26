"""
SQLAlchemy ORM model for unique person identities (face clusters).
Each Person holds a running centroid embedding updated incrementally
as new faces are assigned to it.
"""
import uuid
from datetime import datetime
from typing import Optional, List

from sqlalchemy import String, Integer, DateTime, ForeignKey, Index
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base
from pgvector.sqlalchemy import Vector


class Person(Base):
    """
    Represents a unique identity (cluster) scoped to a user.
    The centroid_embedding is the running mean of all associated face embeddings.
    """
    __tablename__ = "persons"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False
    )

    # User-assigned label (e.g. "Mom"), initially null
    name: Mapped[Optional[str]] = mapped_column(String(150), nullable=True)

    # Running centroid — mean of all face embeddings in this cluster
    centroid_embedding: Mapped[List[float]] = mapped_column(
        Vector(512),
        nullable=False
    )

    # Counter for incremental centroid re-averaging
    face_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)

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

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="persons")
    faces: Mapped[List["Face"]] = relationship(
        "Face",
        back_populates="person",
        cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("idx_persons_user_id", "user_id"),
    )

    def __repr__(self) -> str:
        return f"<Person(id={self.id}, name={self.name}, face_count={self.face_count})>"
