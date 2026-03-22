"""Auth endpoints: register and login."""

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from database import get_db
from models import User
from auth import hash_password, verify_password, create_access_token
from schemas.auth import AuthRequest

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", status_code=status.HTTP_201_CREATED)
async def register_user(body: AuthRequest, db: AsyncSession = Depends(get_db)):
    """
    Register a new user.

    - **username**: 3-150 characters, must be unique.
    - **password**: minimum 6 characters (stored as bcrypt hash).
    """
    result = await db.execute(select(User).where(User.username == body.username))
    if result.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Username already taken"
        )

    user = User(
        username=body.username,
        hashed_password=hash_password(body.password)
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)

    logger.success(f"New user registered: '{body.username}'")
    return {
        "id": str(user.id),
        "username": user.username,
        "message": "User registered successfully"
    }


@router.post("/login")
async def login_user(body: AuthRequest, db: AsyncSession = Depends(get_db)):
    """
    Authenticate a user and return a JWT.

    - On success returns `{ access_token, token_type }`.
    - On failure returns `401 Unauthorized`.
    """
    result = await db.execute(select(User).where(User.username == body.username))
    user = result.scalar_one_or_none()

    if user is None or not verify_password(body.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password"
        )

    token = create_access_token({"sub": str(user.id), "username": user.username})

    logger.success(f"User logged in: '{body.username}'")
    return {"access_token": token, "token_type": "bearer"}
