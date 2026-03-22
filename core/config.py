# Configuration constants for Iris API

# ── Images ──────────────────────────────────────
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
MAX_IMAGE_SIZE = 20 * 1024 * 1024  # 20 MB

# ── Videos ──────────────────────────────────────
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".wmv"}
MAX_VIDEO_SIZE = 50 * 1024 * 1024  # 50 MB (reduced from 500MB for DB storage)
FRAME_EXTRACTION_INTERVAL = 1.0    # Extract 1 frame per second
