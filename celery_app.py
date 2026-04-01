"""
Celery application configuration for Iris background task processing.
Uses Redis Cloud as the message broker.
"""
import os
from pathlib import Path
from dotenv import load_dotenv
from celery import Celery

# Explicitly load .env from the project root (same dir as this file)
load_dotenv(Path(__file__).resolve().parent / ".env")

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery = Celery(
    "iris",
    broker=REDIS_URL,
    include=["tasks.image_tasks", "tasks.video_tasks", "tasks.memory_tasks", "tasks.duplicate_tasks"],
)

celery.conf.update(
    # Serialization
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],

    # Worker behaviour
    worker_concurrency=1,           # Only 1 concurrent ML task (free tier)
    worker_prefetch_multiplier=1,   # Don't prefetch; each task is expensive
    task_acks_late=True,            # Ack after completion for crash safety
    task_track_started=True,        # Track when a task starts running

    # Timeouts
    task_time_limit=600,            # 10 min hard limit
    task_soft_time_limit=300,       # 5 min soft limit (raises SoftTimeLimitExceeded)

    # Cloud Redis connection limits (free tier: 30 connections max)
    broker_pool_limit=3,            # Limit connection pool size
    broker_transport_options={
        "socket_timeout": 15,
        "socket_connect_timeout": 15,
    },

    # Cloud Redis connection resilience
    broker_connection_retry_on_startup=True,
    broker_connection_retry=True,
    broker_connection_max_retries=10,

    # We don't need a result backend — status is tracked in PostgreSQL
    result_backend=None,
)
