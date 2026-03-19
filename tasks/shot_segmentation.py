"""
shot_segmentation.py
HSV histogram-based frame deduplication for video processing.

Compares consecutive frames using color histograms to identify and skip
near-duplicate frames before expensive ML processing (CLIP, YOLO, OCR).
"""

import cv2
import numpy as np


def compute_histogram(frame: np.ndarray, h_bins: int = 50, s_bins: int = 60) -> np.ndarray:
    """
    Compute a normalized 2D color histogram of a frame in HSV color space.

    HSV is more robust to lighting changes than RGB, making it better
    for detecting actual scene changes vs. minor brightness fluctuations.

    Args:
        frame: Input frame in BGR format (as returned by cv2.VideoCapture).
        h_bins: Number of bins for the Hue channel.
        s_bins: Number of bins for the Saturation channel.

    Returns:
        Normalized 2D histogram (H × S channels).
    """
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist(
        images=[hsv_frame],
        channels=[0, 1],
        mask=None,
        histSize=[h_bins, s_bins],
        ranges=[0, 180, 0, 256],
    )

    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def is_duplicate(
    prev_hist: np.ndarray,
    curr_hist: np.ndarray,
    threshold: float = 0.95,
) -> tuple[bool, float]:
    """
    Compare two histograms and determine if the current frame is a duplicate.

    Uses the correlation comparison method (cv2.HISTCMP_CORREL), which
    returns 1.0 for identical histograms and lower values for different ones.

    Args:
        prev_hist: Histogram of the previously kept frame.
        curr_hist: Histogram of the current frame.
        threshold: Similarity threshold (0.0–1.0). Frames with
            similarity >= threshold are considered duplicates.

    Returns:
        Tuple of (is_dup, similarity_score).
    """
    similarity = cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_CORREL)
    return similarity >= threshold, float(similarity)
