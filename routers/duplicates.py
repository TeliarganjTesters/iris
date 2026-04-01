"""Duplicate detection endpoints: trigger scan and retrieve results."""

import json
import os

import redis
from fastapi import APIRouter, Depends, HTTPException
from loguru import logger

from auth import get_current_user
from tasks.duplicate_tasks import detect_duplicates

router = APIRouter(tags=["duplicates"])

_redis_client = None


def _get_redis() -> redis.Redis:
    """Return a cached Redis connection for reading scan results."""
    global _redis_client
    if _redis_client is None:
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        _redis_client = redis.from_url(redis_url, decode_responses=True)
    return _redis_client


@router.post("/duplicates/scan", status_code=202)
async def trigger_duplicate_scan(
    threshold: float = 0.85,
    current_user: dict = Depends(get_current_user),
):
    """
    Trigger a duplicate detection scan for the authenticated user.

    Returns 202 Accepted immediately; the scan runs in the background.
    Poll GET /duplicates to check results.

    Args:
        threshold: Cosine similarity threshold for visual duplicates (default 0.85).
                   Higher = stricter matching. Range: 0.0–1.0.
    """
    if not (0.0 < threshold <= 1.0):
        raise HTTPException(
            status_code=400,
            detail="Threshold must be between 0.0 (exclusive) and 1.0 (inclusive).",
        )

    user_id = current_user["sub"]
    logger.info(f"Duplicate scan triggered for user {user_id} (threshold={threshold})")

    task = detect_duplicates.delay(user_id, threshold=threshold)

    return {
        "message": "Duplicate detection scan started",
        "task_id": task.id,
        "threshold": threshold,
        "status_url": "/duplicates",
    }


@router.get("/duplicates")
async def get_duplicate_results(
    current_user: dict = Depends(get_current_user),
):
    """
    Retrieve the latest duplicate detection scan results.

    Returns:
        - 200 with clusters if scan is completed
        - 202 if scan is still in progress
        - 404 if no scan has been run yet
    """
    user_id = current_user["sub"]
    r = _get_redis()
    cache_key = f"duplicates:{user_id}"

    raw = r.get(cache_key)
    if raw is None:
        raise HTTPException(
            status_code=404,
            detail="No duplicate scan found. Trigger one with POST /duplicates/scan.",
        )

    data = json.loads(raw)

    if data.get("status") == "processing":
        return {"status": "processing", "message": "Scan is in progress. Please poll again."}

    if data.get("status") == "failed":
        raise HTTPException(
            status_code=500,
            detail=f"Duplicate scan failed: {data.get('error', 'Unknown error')}",
        )

    return data
