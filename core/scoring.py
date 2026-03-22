"""Scoring utilities for hybrid search results."""

import numpy as np


def apply_softmax_and_filter(
    scored_items: list,
    score_key: str,
    threshold_pct: float,
    temperature: float = 0.05,
) -> list:
    """Apply threshold filtering then softmax normalization to a sorted list of scored items.

    Args:
        scored_items: List of dicts with a 'scores' sub-dict, sorted descending by score_key.
        score_key: The key inside item['scores'] to use (e.g. 'final').
        threshold_pct: Drop items whose score is below top_score * threshold_pct (0.0–1.0).
        temperature: Softmax temperature. Lower = sharper distribution.

    Adds 'relevance_score' (float 0–1) and 'relevance_pct' (float 0–100) into each
    item['scores'] dict in-place, and returns the filtered list.
    """
    if not scored_items:
        return scored_items

    top_score = scored_items[0]['scores'][score_key]
    cutoff = top_score * threshold_pct

    # Threshold filtering
    filtered = [item for item in scored_items if item['scores'][score_key] >= cutoff]

    if not filtered:
        return filtered

    # Softmax normalization (with numerical stability via max subtraction)
    raw = np.array([item['scores'][score_key] for item in filtered], dtype=np.float64)
    scaled = raw / temperature
    scaled -= scaled.max()
    exp_scores = np.exp(scaled)
    softmax = exp_scores / exp_scores.sum()

    for item, sm in zip(filtered, softmax):
        item['scores']['relevance_score'] = round(float(sm), 4)
        item['scores']['relevance_pct'] = round(float(sm) * 100, 1)

    return filtered
