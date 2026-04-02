"""FastAPI lifespan handler: loads/unloads the CLIP model at startup/shutdown."""

from contextlib import asynccontextmanager

import clip
from fastapi import FastAPI
from loguru import logger

from tasks.device_utils import get_torch_device


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events."""
    # Startup: initialise database tables
    from database import init_db
    logger.info("Initializing database...")
    await init_db()
    logger.success("Database initialized successfully!")

    # Load CLIP model (needed for search query encoding in FastAPI).
    # YOLO and EasyOCR are loaded by the Celery worker, not here.
    logger.info("Loading CLIP model...")
    device = get_torch_device()
    model, preprocess = clip.load("ViT-B/32", device=device)
    app.state.clip_model = model
    app.state.clip_preprocess = preprocess
    app.state.device = device
    logger.success(f"CLIP model loaded successfully on {device}!")

    from core.semantic import init_semantic_model
    init_semantic_model(app.state)

    yield

    # Shutdown: cleanup
    logger.info("Shutting down...")
    if hasattr(app.state, 'clip_model'):
        del app.state.clip_model
        del app.state.clip_preprocess
        logger.info("CLIP model unloaded.")
    if hasattr(app.state, 'semantic_model'):
        del app.state.semantic_model
        del app.state.semantic_matrix
        logger.info("Semantic Bridge models unloaded.")
