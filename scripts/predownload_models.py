import os
import sys
from loguru import logger

# Ensure we can import the 'tasks' module from the project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tasks.ml_models import get_models

def main():
    logger.info("Starting offline pre-download of all ML models...")
    try:
        # This will fetch CLIP, YOLO, EasyOCR, Faster-Whisper, and EfficientNet-B0.
        # It triggers the internal torchvision/huggingface downloading
        # mechanics if the models aren't present in their respective caches.
        get_models()
        logger.success("All models have been successfully cached locally. Safe to start API/Workers!")
    except Exception as e:
        logger.error(f"Failed to pre-download models: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
