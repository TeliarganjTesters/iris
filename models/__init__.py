"""
SQLAlchemy ORM models for Iris API.
Re-exports all model classes for backward-compatible imports.
"""
from models.media_file import MediaFile
from models.image import Image
from models.image_exif import ImageExif
from models.image_embedding import ImageEmbedding
from models.duplicate_embedding import DuplicateEmbedding
from models.detected_object import DetectedObject
from models.extracted_text import ExtractedText
from models.video import Video
from models.video_exif import VideoExif
from models.video_frame import VideoFrame
from models.frame_embedding import FrameEmbedding
from models.frame_detected_object import FrameDetectedObject
from models.frame_extracted_text import FrameExtractedText
from models.video_transcript import VideoTranscript
from models.user import User
from models.memory import Memory
from models.memory_item import MemoryItem

__all__ = [
    "MediaFile",
    "Image",
    "ImageExif",
    "ImageEmbedding",
    "DuplicateEmbedding",
    "DetectedObject",
    "ExtractedText",
    "Video",
    "VideoExif",
    "VideoFrame",
    "FrameEmbedding",
    "FrameDetectedObject",
    "FrameExtractedText",
    "VideoTranscript",
    "User",
    "Memory",
    "MemoryItem",
]

