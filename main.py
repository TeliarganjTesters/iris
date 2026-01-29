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

# Configuration
UPLOAD_DIR = Path("uploads")
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20MB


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


@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    """
    Upload an image file to the server.
    
    Accepts: jpg, jpeg, png, webp, gif
    Max size: 20MB
    """
    # Validate file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"File type not allowed. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    
    # Read file content
    content = await file.read()
    
    # Validate file size
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {MAX_FILE_SIZE // (1024*1024)}MB"
        )
    
    # Ensure upload directory exists
    UPLOAD_DIR.mkdir(exist_ok=True)
    
    # Generate unique filename
    unique_filename = f"{uuid.uuid4()}{file_ext}"
    file_path = UPLOAD_DIR / unique_filename
    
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
