"""
Memory generation logic for "On This Day" memories.

Pipeline:
  1. Date Match  — find media from same day & month in prior years
  2. Interest Scoring — rank by YOLO-detected objects (people, animals, etc.)
  3. Event Clustering — group temporally close items (2-hour window)
"""
import uuid
from datetime import datetime, date, timedelta
from typing import List, Dict, Tuple, Optional

from loguru import logger
from sqlalchemy import select, extract, func, and_, or_
from sqlalchemy.orm import joinedload, selectinload
from sqlalchemy.ext.asyncio import AsyncSession

from models import (
    Image, Video, ImageExif, VideoExif,
    DetectedObject, Memory, MemoryItem,
)
from models.frame_detected_object import FrameDetectedObject
from models.video_frame import VideoFrame


# ── Interest score weights by YOLO class ────────────────────────────
INTEREST_WEIGHTS: Dict[str, float] = {}

_PEOPLE = ["person"]
_ANIMALS = ["cat", "dog", "horse", "bird", "cow", "sheep", "elephant", "bear", "zebra", "giraffe"]
_VEHICLES = ["car", "motorcycle", "bicycle", "airplane", "boat", "truck", "bus", "train"]
_FOOD_SOCIAL = ["wine glass", "cup", "fork", "knife", "cake", "pizza", "dining table"]
_SPORTS = ["sports ball", "tennis racket", "skateboard", "surfboard", "ski", "snowboard", "kite", "frisbee"]

for cls in _PEOPLE:
    INTEREST_WEIGHTS[cls] = 3.0
for cls in _ANIMALS:
    INTEREST_WEIGHTS[cls] = 2.5
for cls in _SPORTS:
    INTEREST_WEIGHTS[cls] = 2.0
for cls in _VEHICLES:
    INTEREST_WEIGHTS[cls] = 1.5
for cls in _FOOD_SOCIAL:
    INTEREST_WEIGHTS[cls] = 1.5

DEFAULT_WEIGHT = 0.5
NO_DETECTION_SCORE = 0.1

# Clustering: max gap between consecutive items in an event
EVENT_GAP_HOURS = 2

# Category labels for title generation (priority order)
CATEGORY_LABELS: Dict[str, str] = {}
for cls in _PEOPLE:
    CATEGORY_LABELS[cls] = "People"
for cls in _ANIMALS:
    CATEGORY_LABELS[cls] = "Animals"
for cls in _VEHICLES:
    CATEGORY_LABELS[cls] = "Travel"
for cls in _FOOD_SOCIAL:
    CATEGORY_LABELS[cls] = "Food & Gathering"
for cls in _SPORTS:
    CATEGORY_LABELS[cls] = "Activity"


# ────────────────────────────────────────────────────────────────────
# Stage 1: Date Match
# ────────────────────────────────────────────────────────────────────

async def _fetch_matching_images(
    db: AsyncSession, user_id: uuid.UUID, today: date,
    debug_use_today: bool = False,
) -> List[Tuple[Image, datetime, int]]:
    """
    Return (image, effective_datetime, years_ago) tuples for images
    captured on the same month & day in any prior year.

    If debug_use_today=True, matches media from today's date (same year)
    and treats it as "1 year ago" for testing purposes.
    """
    query = (
        select(Image)
        .options(selectinload(Image.exif), selectinload(Image.detected_objects))
        .where(
            Image.user_id == user_id,
            Image.processing_status == "completed",
        )
    )
    result = await db.execute(query)
    images = result.scalars().all()

    matches = []
    for img in images:
        # Determine effective capture date
        eff_dt = img.exif.datetime_original if img.exif and img.exif.datetime_original else img.created_at
        if debug_use_today:
            # DEBUG: match media from today itself, fake years_ago=1
            if eff_dt.month == today.month and eff_dt.day == today.day and eff_dt.year == today.year:
                matches.append((img, eff_dt, 1))
        else:
            if eff_dt.month == today.month and eff_dt.day == today.day and eff_dt.year < today.year:
                years_ago = today.year - eff_dt.year
                matches.append((img, eff_dt, years_ago))

    return matches


async def _fetch_matching_videos(
    db: AsyncSession, user_id: uuid.UUID, today: date,
    debug_use_today: bool = False,
) -> List[Tuple[Video, datetime, int]]:
    """
    Return (video, effective_datetime, years_ago) tuples for videos
    captured on the same month & day in any prior year.

    If debug_use_today=True, matches media from today's date (same year)
    and treats it as "1 year ago" for testing purposes.
    """
    query = (
        select(Video)
        .options(selectinload(Video.exif), selectinload(Video.frames).selectinload(VideoFrame.detected_objects))
        .where(
            Video.user_id == user_id,
            Video.processing_status == "completed",
        )
    )
    result = await db.execute(query)
    videos = result.scalars().all()

    matches = []
    for vid in videos:
        eff_dt = vid.exif.creation_time if vid.exif and vid.exif.creation_time else vid.created_at
        if debug_use_today:
            # DEBUG: match media from today itself, fake years_ago=1
            if eff_dt.month == today.month and eff_dt.day == today.day and eff_dt.year == today.year:
                matches.append((vid, eff_dt, 1))
        else:
            if eff_dt.month == today.month and eff_dt.day == today.day and eff_dt.year < today.year:
                years_ago = today.year - eff_dt.year
                matches.append((vid, eff_dt, years_ago))

    return matches


# ────────────────────────────────────────────────────────────────────
# Stage 2: Interest Scoring
# ────────────────────────────────────────────────────────────────────

def _score_image(image: Image) -> float:
    """Compute interest score for an image from its YOLO detections."""
    if not image.detected_objects:
        return NO_DETECTION_SCORE

    score = 0.0
    for obj in image.detected_objects:
        weight = INTEREST_WEIGHTS.get(obj.class_name, DEFAULT_WEIGHT)
        score += weight * obj.confidence
    return round(score, 3)


def _score_video(video: Video) -> float:
    """Compute interest score for a video from its frame detections."""
    all_detections = []
    for frame in (video.frames or []):
        all_detections.extend(frame.detected_objects or [])

    if not all_detections:
        return NO_DETECTION_SCORE

    # Use best detection per class across frames to avoid
    # inflating score from repeated detections of the same object
    best_per_class: Dict[str, float] = {}
    for obj in all_detections:
        key = obj.class_name
        best_per_class[key] = max(best_per_class.get(key, 0.0), obj.confidence)

    score = 0.0
    for cls, confidence in best_per_class.items():
        weight = INTEREST_WEIGHTS.get(cls, DEFAULT_WEIGHT)
        score += weight * confidence
    return round(score, 3)


def _get_detected_classes_image(image: Image) -> List[str]:
    """Return list of detected class names for an image."""
    return [obj.class_name for obj in (image.detected_objects or [])]


def _get_detected_classes_video(video: Video) -> List[str]:
    """Return deduplicated list of detected class names across video frames."""
    classes = set()
    for frame in (video.frames or []):
        for obj in (frame.detected_objects or []):
            classes.add(obj.class_name)
    return list(classes)


# ────────────────────────────────────────────────────────────────────
# Stage 3: Event Clustering
# ────────────────────────────────────────────────────────────────────

def _generate_title(all_classes: List[str]) -> str:
    """
    Generate a natural, engaging title from the detected object classes
    in a memory cluster. Uses a phrase bank keyed by category combos,
    with random selection for variety.
    """
    import random

    # ── Phrase bank: keyed by frozenset of categories present ────
    # Single-category phrases
    _PHRASES: Dict[frozenset, List[str]] = {
        frozenset({"People"}): [
            "Faces & Laughter",
            "Moments with Loved Ones",
            "Together Again",
            "The People We Cherish",
            "Good Company",
            "Smiles All Around",
        ],
        frozenset({"Animals"}): [
            "Furry Companions",
            "Pawprints in Time",
            "Wild Encounters",
            "Creatures Big & Small",
            "Tails & Whiskers",
        ],
        frozenset({"Travel"}): [
            "On the Road",
            "Miles & Memories",
            "Chasing Horizons",
            "Journey Through Time",
            "Wheels of Adventure",
        ],
        frozenset({"Food & Gathering"}): [
            "Feasts & Flavors",
            "Around the Table",
            "A Taste of the Past",
            "Good Food, Good Times",
            "Bites to Remember",
        ],
        frozenset({"Activity"}): [
            "Game On",
            "In the Zone",
            "Active Days",
            "Thrills & Spills",
            "Playing It Back",
        ],
        # Multi-category combos
        frozenset({"People", "Animals"}): [
            "Best Friends, Two & Four-Legged",
            "People & Their Pets",
            "Companions of Every Kind",
        ],
        frozenset({"People", "Travel"}): [
            "Adventures Together",
            "Road Trip Rewind",
            "Journeys with Friends",
        ],
        frozenset({"People", "Food & Gathering"}): [
            "Dinner with the Crew",
            "Shared Plates & Stories",
            "Gathered Around the Table",
        ],
        frozenset({"People", "Activity"}): [
            "Fun & Games",
            "Playing Together",
            "Active Moments with Friends",
        ],
        frozenset({"Animals", "Activity"}): [
            "Playful Companions",
            "Outdoor Fun with Furry Friends",
        ],
        frozenset({"Travel", "Activity"}): [
            "Adventure Awaits",
            "Thrill Seekers",
        ],
    }

    # Generic fallbacks when no specific combo matches
    _GENERIC = [
        "A Look Back",
        "Captured Moments",
        "Through the Lens",
        "Snapshots in Time",
        "Pages from the Past",
        "Yesterday Once More",
        "Rewinding the Clock",
    ]

    if not all_classes:
        return random.choice(_GENERIC)

    # Map classes to category labels and count
    category_counts: Dict[str, int] = {}
    for cls in all_classes:
        label = CATEGORY_LABELS.get(cls, "Moments")
        category_counts[label] = category_counts.get(label, 0) + 1

    # Sort by count descending, take top 2
    sorted_cats = sorted(category_counts.items(), key=lambda x: x[1], reverse=True)
    top_labels = [cat for cat, _ in sorted_cats[:2]]

    # Try the exact combo first
    combo_key = frozenset(top_labels)
    if combo_key in _PHRASES:
        return random.choice(_PHRASES[combo_key])

    # Fall back to the single dominant category
    single_key = frozenset([top_labels[0]])
    if single_key in _PHRASES:
        return random.choice(_PHRASES[single_key])

    return random.choice(_GENERIC)


def _cluster_into_events(
    items: List[dict],
) -> List[List[dict]]:
    """
    Group items into events based on temporal proximity.
    Items within EVENT_GAP_HOURS of each other belong to the same event.

    Each item dict must have an 'effective_dt' key (datetime).
    Items are assumed to be from the same year.
    """
    if not items:
        return []

    # Sort by effective datetime
    sorted_items = sorted(items, key=lambda x: x["effective_dt"])

    clusters: List[List[dict]] = []
    current_cluster = [sorted_items[0]]

    for item in sorted_items[1:]:
        gap = item["effective_dt"] - current_cluster[-1]["effective_dt"]
        if gap <= timedelta(hours=EVENT_GAP_HOURS):
            current_cluster.append(item)
        else:
            clusters.append(current_cluster)
            current_cluster = [item]

    clusters.append(current_cluster)
    return clusters


# ────────────────────────────────────────────────────────────────────
# Main orchestrator
# ────────────────────────────────────────────────────────────────────

async def generate_memories_for_user(
    db: AsyncSession,
    user_id: uuid.UUID,
    target_date: Optional[date] = None,
    debug_use_today: bool = False,
) -> List[Memory]:
    """
    Generate "On This Day" memories for a user.

    1. Find media from same day & month in prior years
    2. Score each item by detected objects
    3. Cluster into events by 2-hour time windows
    4. Filter weak events
    5. Persist Memory + MemoryItem rows
    6. Clean up stale memories (>7 days old)

    If debug_use_today=True, uses today's media instead of requiring
    prior-year matches (for testing).

    Returns the list of created Memory objects.
    """
    today = target_date or date.today()
    logger.info(
        f"[Memories] Generating On This Day for user={user_id}, "
        f"date={today}, debug_use_today={debug_use_today}"
    )

    # Check if memories already exist for today
    existing = await db.execute(
        select(Memory)
        .options(selectinload(Memory.items))
        .where(
            Memory.user_id == user_id,
            Memory.memory_date >= today,  # memories created for today
            Memory.created_at >= datetime(today.year, today.month, today.day),
        )
    )
    existing_memories = existing.scalars().all()
    if existing_memories:
        logger.info(f"[Memories] Found {len(existing_memories)} cached memories for today")
        return existing_memories

    # Stage 1: Date match
    image_matches = await _fetch_matching_images(db, user_id, today, debug_use_today)
    video_matches = await _fetch_matching_videos(db, user_id, today, debug_use_today)

    logger.info(
        f"[Memories] Date match: {len(image_matches)} images, "
        f"{len(video_matches)} videos from this day in past years"
    )

    if not image_matches and not video_matches:
        return []

    # Stage 2: Score and build item dicts
    scored_items: List[dict] = []

    for img, eff_dt, years_ago in image_matches:
        score = _score_image(img)
        classes = _get_detected_classes_image(img)
        scored_items.append({
            "type": "image",
            "record": img,
            "effective_dt": eff_dt,
            "years_ago": years_ago,
            "score": score,
            "classes": classes,
        })

    for vid, eff_dt, years_ago in video_matches:
        score = _score_video(vid)
        classes = _get_detected_classes_video(vid)
        scored_items.append({
            "type": "video",
            "record": vid,
            "effective_dt": eff_dt,
            "years_ago": years_ago,
            "score": score,
            "classes": classes,
        })

    # Group by years_ago, then cluster each year independently
    by_year: Dict[int, List[dict]] = {}
    for item in scored_items:
        ya = item["years_ago"]
        by_year.setdefault(ya, []).append(item)

    created_memories: List[Memory] = []

    for years_ago, year_items in sorted(by_year.items()):
        # Stage 3: Cluster into events
        clusters = _cluster_into_events(year_items)

        for cluster in clusters:
            # Collect all detected classes in this cluster
            all_classes = []
            for item in cluster:
                all_classes.extend(item["classes"])

            # Sort items by score descending
            cluster.sort(key=lambda x: x["score"], reverse=True)

            # Filter: skip weak single-item clusters
            if len(cluster) == 1 and cluster[0]["score"] < 3.0:
                continue

            # Generate title
            title = _generate_title(all_classes)

            # Determine cover (highest scoring item)
            cover = cluster[0]
            cover_image_id = cover["record"].id if cover["type"] == "image" else None
            cover_video_id = cover["record"].id if cover["type"] == "video" else None

            # Historical date for this memory
            memory_date = cluster[0]["effective_dt"].date()

            # Create Memory
            memory = Memory(
                user_id=user_id,
                title=title,
                memory_date=memory_date,
                years_ago=years_ago,
                cover_image_id=cover_image_id,
                cover_video_id=cover_video_id,
            )
            db.add(memory)
            await db.flush()  # get the memory.id

            # Create MemoryItems
            for position, item in enumerate(cluster):
                mi = MemoryItem(
                    memory_id=memory.id,
                    image_id=item["record"].id if item["type"] == "image" else None,
                    video_id=item["record"].id if item["type"] == "video" else None,
                    interest_score=item["score"],
                    position=position,
                )
                db.add(mi)

            created_memories.append(memory)

    # Clean up stale memories (older than 7 days)
    stale_cutoff = datetime.utcnow() - timedelta(days=7)
    stale_query = select(Memory).where(
        Memory.user_id == user_id,
        Memory.created_at < stale_cutoff,
    )
    stale_result = await db.execute(stale_query)
    stale_memories = stale_result.scalars().all()
    for stale in stale_memories:
        await db.delete(stale)

    await db.commit()

    logger.success(
        f"[Memories] Created {len(created_memories)} memories, "
        f"cleaned {len(stale_memories)} stale entries"
    )

    # Reload with relationships
    if created_memories:
        ids = [m.id for m in created_memories]
        reload = await db.execute(
            select(Memory)
            .options(selectinload(Memory.items))
            .where(Memory.id.in_(ids))
            .order_by(Memory.years_ago)
        )
        created_memories = reload.scalars().all()

    return created_memories
