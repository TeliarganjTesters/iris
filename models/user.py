"""
SQLAlchemy ORM model for user accounts.
"""
import uuid
from datetime import datetime
from typing import List

from sqlalchemy import String, DateTime, Index
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class User(Base):
    """
    Stores registered user accounts for authentication.
    """
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )
    username: Mapped[str] = mapped_column(
        String(150),
        unique=True,
        nullable=False
    )
    hashed_password: Mapped[str] = mapped_column(
        String(255),
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False
    )

    # Reverse relationships to owned media
    images: Mapped[List["Image"]] = relationship("Image", back_populates="user")
    videos: Mapped[List["Video"]] = relationship("Video", back_populates="user")
    persons: Mapped[List["Person"]] = relationship("Person", back_populates="user")

    __table_args__ = (
        Index("idx_users_username", "username"),
    )

    def __repr__(self) -> str:
        return f"<User(id={self.id}, username={self.username})>"
