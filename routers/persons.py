"""Person (face cluster) endpoints: list, detail, rename, merge."""

import uuid
from typing import Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from loguru import logger
from pydantic import BaseModel
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from auth import get_current_user
from database import get_db
from models import Person, Face, Image

router = APIRouter(tags=["persons"])


# ── Schemas ────────────────────────────────────────────────────

class PersonRenameRequest(BaseModel):
    name: str


class PersonMergeRequest(BaseModel):
    source_person_id: str
    target_person_id: str


# ── Endpoints ──────────────────────────────────────────────────

@router.get("/persons")
async def list_persons(
    skip: int = 0,
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """List all persons (face groups) for the authenticated user."""
    user_uuid = uuid.UUID(current_user["sub"])

    result = await db.execute(
        select(Person)
        .where(Person.user_id == user_uuid)
        .order_by(Person.updated_at.desc())
        .offset(skip)
        .limit(limit)
    )
    persons = result.scalars().all()

    items = []
    for p in persons:
        # Fetch a representative face to provide a thumbnail
        face_result = await db.execute(
            select(Face)
            .where(Face.person_id == p.id)
            .join(Image, Face.image_id == Image.id)
            .options(selectinload(Face.image))
            .limit(1)
        )
        rep_face = face_result.scalar_one_or_none()
        rep_image_url = None
        if rep_face and rep_face.image:
            img = rep_face.image
            rep_image_url = (
                f"/media/{img.storage_url}" if img.storage_url
                else f"/media/{img.media_file_id}" if img.media_file_id
                else None
            )

        items.append({
            "id": str(p.id),
            "name": p.name,
            "face_count": p.face_count,
            "representative_image_url": rep_image_url,
            "created_at": p.created_at.isoformat(),
            "updated_at": p.updated_at.isoformat(),
        })

    return {"persons": items, "skip": skip, "limit": limit}


@router.get("/persons/{person_id}")
async def get_person_details(
    person_id: str,
    skip: int = 0,
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """Get details of a person including the images they appear in."""
    try:
        person_uuid = uuid.UUID(person_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid person ID format")

    user_uuid = uuid.UUID(current_user["sub"])

    result = await db.execute(
        select(Person)
        .where(Person.id == person_uuid, Person.user_id == user_uuid)
    )
    person = result.scalar_one_or_none()
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")

    # Fetch images this person appears in
    face_result = await db.execute(
        select(Face)
        .where(Face.person_id == person_uuid)
        .options(selectinload(Face.image))
        .offset(skip)
        .limit(limit)
    )
    faces = face_result.scalars().all()

    images_list = []
    for f in faces:
        img = f.image
        if img:
            images_list.append({
                "image_id": str(img.id),
                "media_url": (
                    f"/media/{img.storage_url}" if img.storage_url
                    else f"/media/{img.media_file_id}" if img.media_file_id
                    else None
                ),
                "thumbnail_url": (
                    f"/media/{img.thumbnail_url}" if img.thumbnail_url else None
                ),
                "face_bbox": {
                    "x": f.bbox_x,
                    "y": f.bbox_y,
                    "width": f.bbox_width,
                    "height": f.bbox_height,
                },
                "confidence": f.confidence,
            })

    return {
        "id": str(person.id),
        "name": person.name,
        "face_count": person.face_count,
        "images": images_list,
        "skip": skip,
        "limit": limit,
        "created_at": person.created_at.isoformat(),
        "updated_at": person.updated_at.isoformat(),
    }


@router.patch("/persons/{person_id}")
async def rename_person(
    person_id: str,
    body: PersonRenameRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """Rename a person (assign a user-friendly label)."""
    try:
        person_uuid = uuid.UUID(person_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid person ID format")

    user_uuid = uuid.UUID(current_user["sub"])

    result = await db.execute(
        select(Person)
        .where(Person.id == person_uuid, Person.user_id == user_uuid)
    )
    person = result.scalar_one_or_none()
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")

    person.name = body.name
    await db.commit()
    await db.refresh(person)

    logger.info(f"Person {person_id} renamed to '{body.name}'")
    return {
        "id": str(person.id),
        "name": person.name,
        "face_count": person.face_count,
    }


@router.post("/persons/merge")
async def merge_persons(
    body: PersonMergeRequest,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    Merge two persons into one.
    All faces from source_person are moved to target_person.
    The centroid is recalculated as a weighted average, then source is deleted.
    """
    try:
        source_uuid = uuid.UUID(body.source_person_id)
        target_uuid = uuid.UUID(body.target_person_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid person ID format")

    if source_uuid == target_uuid:
        raise HTTPException(status_code=400, detail="Cannot merge a person with itself")

    user_uuid = uuid.UUID(current_user["sub"])

    # Load both persons
    src_result = await db.execute(
        select(Person).where(Person.id == source_uuid, Person.user_id == user_uuid)
    )
    source = src_result.scalar_one_or_none()

    tgt_result = await db.execute(
        select(Person).where(Person.id == target_uuid, Person.user_id == user_uuid)
    )
    target = tgt_result.scalar_one_or_none()

    if not source:
        raise HTTPException(status_code=404, detail="Source person not found")
    if not target:
        raise HTTPException(status_code=404, detail="Target person not found")

    # Recalculate centroid as weighted average
    src_centroid = np.array(source.centroid_embedding)
    tgt_centroid = np.array(target.centroid_embedding)
    total_count = source.face_count + target.face_count
    new_centroid = (
        (tgt_centroid * target.face_count + src_centroid * source.face_count) / total_count
    )

    target.centroid_embedding = new_centroid.tolist()
    target.face_count = total_count

    # Re-assign all faces from source to target
    face_result = await db.execute(
        select(Face).where(Face.person_id == source_uuid)
    )
    faces = face_result.scalars().all()
    for f in faces:
        f.person_id = target_uuid

    # Delete source person
    await db.delete(source)
    await db.commit()
    await db.refresh(target)

    logger.info(
        f"Merged person {body.source_person_id} into {body.target_person_id} "
        f"(new face_count={target.face_count})"
    )

    return {
        "message": "Persons merged successfully",
        "id": str(target.id),
        "name": target.name,
        "face_count": target.face_count,
    }
