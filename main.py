import os
import uuid
from pathlib import Path

import aiofiles
from fastapi import FastAPI, File, UploadFile, HTTPException

app = FastAPI(
    title="Iris API",
    description="Image Recognition and Indexing Service",
    version="0.1.0"
)

# Configuration - Uploads
UPLOAD_DIR = Path("uploads")
IMAGE_UPLOAD_DIR = UPLOAD_DIR / "images"
VIDEO_UPLOAD_DIR = UPLOAD_DIR / "videos"

# Configuration - Images
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
MAX_IMAGE_SIZE = 20 * 1024 * 1024  # 20MB

# Configuration - Videos
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".wmv"}
MAX_VIDEO_SIZE = 500 * 1024 * 1024  # 500MB


@app.get("/health")
async def health_check():
    """Health check endpoint to verify the API is running."""
    return {"status": "healthy", "message": "Iris API is up and running"}


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Iris API",
        "version": "0.1.0",
        "docs": "/docs"
    }


@app.post("/upload/image")
async def upload_image(file: UploadFile = File(...)):
    """
    Upload an image file to the server.
    
    Accepts: jpg, jpeg, png, webp, gif
    Max size: 20MB
    """
    # Validate file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"File type not allowed. Allowed types: {', '.join(ALLOWED_IMAGE_EXTENSIONS)}"
        )
    
    # Read file content
    content = await file.read()
    
    # Validate file size
    if len(content) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {MAX_IMAGE_SIZE // (1024*1024)}MB"
        )
    
    # Ensure upload directory exists
    IMAGE_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    
    # Generate unique filename
    unique_filename = f"{uuid.uuid4()}{file_ext}"
    file_path = IMAGE_UPLOAD_DIR / unique_filename
    
    # Save file
    async with aiofiles.open(file_path, "wb") as f:
        await f.write(content)
    
    return {
        "message": "Image uploaded successfully",
        "filename": unique_filename,
        "original_filename": file.filename,
        "size_bytes": len(content),
        "path": str(file_path)
    }


@app.post("/upload/video")
async def upload_video(file: UploadFile = File(...)):
    """
    Upload a video file to the server.
    
    Accepts: mp4, mov, avi, mkv, webm, wmv
    Max size: 500MB
    """
    # Validate file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"File type not allowed. Allowed types: {', '.join(ALLOWED_VIDEO_EXTENSIONS)}"
        )
    
    # Read file content
    content = await file.read()
    
    # Validate file size
    if len(content) > MAX_VIDEO_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {MAX_VIDEO_SIZE // (1024*1024)}MB"
        )
    
    # Ensure upload directory exists
    VIDEO_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    
    # Generate unique filename
    unique_filename = f"{uuid.uuid4()}{file_ext}"
    file_path = VIDEO_UPLOAD_DIR / unique_filename
    
    # Save file
    async with aiofiles.open(file_path, "wb") as f:
        await f.write(content)
    
    return {
        "message": "Video uploaded successfully",
        "filename": unique_filename,
        "original_filename": file.filename,
        "size_bytes": len(content),
        "path": str(file_path)
    }

