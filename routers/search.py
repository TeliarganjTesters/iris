"""Search endpoints: hybrid image search and hybrid video search."""

import time
import uuid

import clip
import torch
from fastapi import APIRouter, Depends, Request, HTTPException
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, text
from sqlalchemy.orm import selectinload
import warnings
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API.*")
    from stopwordsiso import stopwords

from database import get_db
from models import Image, Video, FrameDetectedObject, FrameExtractedText, ImageEmbedding
from auth import get_current_user
from core.scoring import apply_softmax_and_filter

router = APIRouter(tags=["search"])
en_stopwords = stopwords("en")


def _encode_query(query: str, request: Request) -> list:
    """Encode a text query with CLIP; returns embedding as a Python list."""
    clip_model = request.app.state.clip_model
    device = request.app.state.device
    query_text = clip.tokenize([query]).to(device)
    with torch.no_grad():
        emb = clip_model.encode_text(query_text)
        emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.squeeze().cpu().numpy().tolist()


def _empty_response(query: str, weights: dict, search_start: float) -> dict:
    elapsed = time.perf_counter() - search_start
    return {
        "query": query,
        "results": [],
        "total_results": 0,
        "search_time_ms": round(elapsed * 1000, 1),
        "weights": weights,
    }


# ── Image search ─────────────────────────────────────────────────────────────

@router.get("/search")
async def search_images(
    request: Request,
    query: str,
    limit: int = 20,
    clip_weight: float = 0.5,
    object_weight: float = 0.3,
    text_weight: float = 0.2,
    threshold_pct: float = 0.80,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    Search images using hybrid approach:
    - CLIP semantic similarity
    - Exact object name matching (YOLO classes)
    - Token overlap for OCR text

    Results below `threshold_pct` of the top score are filtered out.
    Each result includes `relevance_score` (0–1) and `relevance_pct` (0–100)
    computed via softmax normalization over the filtered result set.
    """
    search_start = time.perf_counter()
    logger.info(f"Search query: '{query}'")

    from core.semantic import get_semantic_classes
    
    query_tokens = set(query.lower().split())
    query_tokens = {token for token in query_tokens if token not in en_stopwords}
    
    semantic_classes = get_semantic_classes(" ".join(query_tokens), request)
    query_tokens.update(semantic_classes)
    user_uuid = uuid.UUID(current_user["sub"])
    weights = {"clip": clip_weight, "object": object_weight, "text": text_weight}
    embedding_list = _encode_query(query, request)
    vector_search_limit = max(50, limit * 2)

    rpc = text("""
        SELECT image_id, image_filename, image_url, similarity
        FROM match_images(
            CAST(:embedding AS vector), :threshold, :match_limit, :user_id
        )
    """)
    pg_result = await db.execute(rpc, {
        "embedding": str(embedding_list),
        "threshold": 0.1,
        "match_limit": vector_search_limit,
        "user_id": user_uuid,
    })
    vector_matches = pg_result.mappings().all()

    if not vector_matches:
        return _empty_response(query, weights, search_start)

    top_image_ids = [row["image_id"] for row in vector_matches]
    clip_scores = {row["image_id"]: row["similarity"] for row in vector_matches}

    result = await db.execute(
        select(Image)
        .options(selectinload(Image.detected_objects), selectinload(Image.extracted_texts))
        .where(Image.id.in_(top_image_ids))
    )
    images = result.scalars().all()

    image_scores = []
    for image in images:
        scores = {'clip': clip_scores.get(image.id, 0.0), 'object': 0.0, 'text': 0.0, 'final': 0.0}
        matched_objects, matched_texts = [], []

        if image.detected_objects:
            max_conf = 0.0
            for obj in image.detected_objects:
                if obj.class_name.lower() in query_tokens:
                    matched_objects.append(obj.class_name)
                    max_conf = max(max_conf, obj.confidence)
            scores['object'] = max_conf

        if image.extracted_texts:
            max_conf = 0.0
            for tr in image.extracted_texts:
                extracted_lower = tr.text.lower()
                for token in query_tokens:
                    if token in extracted_lower:
                        if tr.text not in matched_texts:
                            matched_texts.append(tr.text)
                        max_conf = max(max_conf, tr.confidence)
            scores['text'] = max_conf

        scores['final'] = (clip_weight * scores['clip'] +
                           object_weight * scores['object'] +
                           text_weight * scores['text'])
        image_scores.append({'image': image, 'scores': scores,
                             'matched_objects': matched_objects, 'matched_texts': matched_texts})

    image_scores.sort(key=lambda x: x['scores']['final'], reverse=True)
    image_scores = apply_softmax_and_filter(image_scores, 'final', threshold_pct)
    top_results = image_scores[:limit]

    elapsed = time.perf_counter() - search_start
    logger.success(f"Search completed in {elapsed*1000:.1f}ms — {len(top_results)} results for '{query}'")

    return {
        "query": query,
        "results": [
            {
                "image_id": str(item['image'].id),
                "media_url": (
                    f"/media/{item['image'].media_file_id}" if item['image'].media_file_id
                    else f"/media/{item['image'].storage_url}" if item['image'].storage_url else None
                ),
                "original_filename": item['image'].original_filename,
                "scores": {
                    "clip": round(item['scores']['clip'], 4),
                    "object": round(item['scores']['object'], 4),
                    "text": round(item['scores']['text'], 4),
                    "final": round(item['scores']['final'], 4),
                    "relevance_score": item['scores'].get('relevance_score', 0.0),
                    "relevance_pct": item['scores'].get('relevance_pct', 0.0),
                },
                "matched_objects": list(set(item['matched_objects'])),
                "matched_texts": item['matched_texts'][:5],
            }
            for item in top_results
        ],
        "total_results": len(top_results),
        "search_time_ms": round(elapsed * 1000, 1),
        "weights": weights,
    }


@router.get("/search/images/{image_id}/similar")
async def search_similar_images(
    image_id: str,
    limit: int = 20,
    threshold_pct: float = 0.80,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    Reverse image search: find visually similar images using the source image's CLIP embedding.
    Excludes the original image from the results.
    We only use the vector 'similarity' score for strict visual/semantic relevance.
    """
    search_start = time.perf_counter()
    logger.info(f"Similar image search for source image_id: '{image_id}'")

    try:
        source_uuid = uuid.UUID(image_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image ID format")

    user_uuid = uuid.UUID(current_user["sub"])

    # 1. Fetch the source image's embedding
    result = await db.execute(
        select(ImageEmbedding)
        .join(Image)
        .where(Image.id == source_uuid, Image.user_id == user_uuid)
    )
    embedding_record = result.scalar_one_or_none()
    
    if not embedding_record:
        raise HTTPException(
            status_code=404, 
            detail="Source image not found, or it lacks a computed CLIP embedding."
        )

    # 2. Extract the vector as a Python list
    embedding_raw = embedding_record.embedding
    embedding_list = embedding_raw.tolist() if hasattr(embedding_raw, 'tolist') else list(embedding_raw)

    # 3. Use pgvector to find nearest neighbors
    # We fetch extra results to ensure we have enough even after excluding the source image
    vector_search_limit = max(50, limit * 2)
    rpc = text("""
        SELECT image_id, image_filename, image_url, similarity
        FROM match_images(
            CAST(:embedding AS vector), :threshold, :match_limit, :user_id
        )
    """)
    pg_result = await db.execute(rpc, {
        "embedding": str(embedding_list),
        "threshold": 0.1,
        "match_limit": vector_search_limit,
        "user_id": user_uuid,
    })
    vector_matches = pg_result.mappings().all()

    # Filter out the source image itself
    filtered_matches = [row for row in vector_matches if row["image_id"] != source_uuid]

    if not filtered_matches:
        elapsed = time.perf_counter() - search_start
        return {
            "source_image_id": image_id,
            "results": [],
            "total_results": 0,
            "search_time_ms": round(elapsed * 1000, 1)
        }

    # 4. Fetch the Image entities to construct the response
    top_image_ids = [row["image_id"] for row in filtered_matches]
    clip_scores = {row["image_id"]: row["similarity"] for row in filtered_matches}

    images_result = await db.execute(
        select(Image)
        .where(Image.id.in_(top_image_ids))
    )
    images = images_result.scalars().all()

    # 5. Build standard search score structures with only CLIP scores
    image_scores = []
    for image in images:
        clip_score = clip_scores.get(image.id, 0.0)
        # For pure similarity search, final score = clip score
        scores = {'clip': clip_score, 'object': 0.0, 'text': 0.0, 'final': clip_score}
        image_scores.append({
            'image': image, 
            'scores': scores,
            'matched_objects': [], 
            'matched_texts': []
        })

    image_scores.sort(key=lambda x: x['scores']['final'], reverse=True)
    image_scores = apply_softmax_and_filter(image_scores, 'final', threshold_pct)
    top_results = image_scores[:limit]

    elapsed = time.perf_counter() - search_start
    logger.success(f"Similar image search finished in {elapsed*1000:.1f}ms — {len(top_results)} results")

    # 6. Format identical to standard search output, focusing entirely on pure visual similarity
    return {
        "source_image_id": image_id,
        "results": [
            {
                "image_id": str(item['image'].id),
                "media_url": (
                    f"/media/{item['image'].media_file_id}" if item['image'].media_file_id
                    else f"/media/{item['image'].storage_url}" if item['image'].storage_url else None
                ),
                "original_filename": item['image'].original_filename,
                "scores": {
                    "clip": round(item['scores']['clip'], 4),
                    "object": 0.0,
                    "text": 0.0,
                    "final": round(item['scores']['final'], 4),
                    "relevance_score": item['scores'].get('relevance_score', 0.0),
                    "relevance_pct": item['scores'].get('relevance_pct', 0.0),
                },
                "matched_objects": [],
                "matched_texts": [],
            }
            for item in top_results
        ],
        "total_results": len(top_results),
        "search_time_ms": round(elapsed * 1000, 1),
    }


# ── Video search ─────────────────────────────────────────────────────────────

@router.get("/search/videos")
async def search_videos(
    request: Request,
    query: str,
    limit: int = 10,
    clip_weight: float = 0.4,
    object_weight: float = 0.3,
    text_weight: float = 0.15,
    transcript_weight: float = 0.15,
    threshold_pct: float = 0.80,
    db: AsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    Search videos using hybrid approach across all frames:
    - CLIP semantic similarity (via pgvector on frames)
    - Exact object name matching (YOLO classes across frames)
    - Token overlap for OCR text (text extracted from frames)

    Each video is scored by aggregating the best scores from its frames.
    Returns ranked results with individual scores and best matching frame info.
    """
    search_start = time.perf_counter()
    logger.info(f"Video search query: '{query}'")

    from core.semantic import get_semantic_classes
    
    query_tokens = set(query.lower().split())
    query_tokens = {token for token in query_tokens if token not in en_stopwords}

    semantic_classes = get_semantic_classes(" ".join(query_tokens), request)
    query_tokens.update(semantic_classes)
    user_uuid = uuid.UUID(current_user["sub"])
    weights = {"clip": clip_weight, "object": object_weight, "text": text_weight}
    embedding_list = _encode_query(query, request)
    vector_search_limit = max(100, limit * 5)

    rpc = text("""
        SELECT
            f.video_id, f.id as frame_id,
            v.original_filename as video_filename,
            v.media_file_id,
            1 - (e.embedding <=> CAST(:embedding AS vector)) as similarity
        FROM frame_embeddings e
        JOIN video_frames f ON e.frame_id = f.id
        JOIN videos v ON f.video_id = v.id
        WHERE v.user_id = :user_id
          AND v.processing_status = 'completed'
          AND 1 - (e.embedding <=> CAST(:embedding AS vector)) > :threshold
        ORDER BY e.embedding <=> CAST(:embedding AS vector)
        LIMIT :match_limit
    """)
    pg_result = await db.execute(rpc, {
        "embedding": str(embedding_list),
        "threshold": 0.1,
        "match_limit": vector_search_limit,
        "user_id": user_uuid,
    })
    vector_matches = pg_result.mappings().all()

    if not vector_matches:
        return _empty_response(query, weights, search_start)

    # Group by video; keep best frame per video for CLIP score
    video_best_frames: dict = {}
    video_ids: set = set()
    for row in vector_matches:
        vid_id = row["video_id"]
        video_ids.add(vid_id)
        if vid_id not in video_best_frames or row['similarity'] > video_best_frames[vid_id]['similarity']:
            video_best_frames[vid_id] = {
                'frame_id': row['frame_id'],
                'similarity': row['similarity'],
                'video_filename': row['video_filename'],
                'media_file_id': row['media_file_id'],
            }

    videos_query = await db.execute(
        select(Video)
        .options(selectinload(Video.frames), selectinload(Video.transcripts))
        .where(Video.id.in_(list(video_ids)))
    )
    videos = videos_query.scalars().all()

    video_scores = []
    for video in videos:
        scores = {
            'clip': video_best_frames[video.id]['similarity'],
            'object': 0.0, 'text': 0.0, 'transcript': 0.0, 'final': 0.0,
        }
        best_clip_frame_id = video_best_frames[video.id]['frame_id']
        best_clip_frame = next((f for f in video.frames if f.id == best_clip_frame_id), None)
        all_matched_objects, all_matched_texts, all_matched_transcripts = [], [], []

        if hasattr(video, "transcripts") and video.transcripts:
            for tr in video.transcripts:
                tr_lower = tr.text.lower()
                for token in query_tokens:
                    if token in tr_lower:
                        all_matched_transcripts.append({
                            "text": tr.text,
                            "start_time": tr.start_time,
                            "end_time": tr.end_time
                        })
                        scores['transcript'] = 1.0

        frame_ids = [f.id for f in video.frames]
        if frame_ids:
            obj_result = await db.execute(
                select(FrameDetectedObject).where(FrameDetectedObject.frame_id.in_(frame_ids))
            )
            all_frame_objects = obj_result.scalars().all()

            text_result = await db.execute(
                select(FrameExtractedText).where(FrameExtractedText.frame_id.in_(frame_ids))
            )
            all_frame_texts = text_result.scalars().all()

            objects_by_frame: dict = {}
            for obj in all_frame_objects:
                objects_by_frame.setdefault(obj.frame_id, []).append(obj)

            texts_by_frame: dict = {}
            for txt in all_frame_texts:
                texts_by_frame.setdefault(txt.frame_id, []).append(txt)

            for frame in video.frames:
                for obj in objects_by_frame.get(frame.id, []):
                    if obj.class_name.lower() in query_tokens:
                        all_matched_objects.append({
                            "class_name": obj.class_name, "confidence": obj.confidence,
                            "frame_number": frame.frame_number, "timestamp": frame.timestamp_seconds,
                        })
                        scores['object'] = max(scores['object'], obj.confidence)

                for tr in texts_by_frame.get(frame.id, []):
                    for token in query_tokens:
                        if token in tr.text.lower():
                            all_matched_texts.append({
                                "text": tr.text, "confidence": tr.confidence,
                                "frame_number": frame.frame_number, "timestamp": frame.timestamp_seconds,
                            })
                            scores['text'] = max(scores['text'], tr.confidence)

        scores['final'] = (clip_weight * scores['clip'] +
                           object_weight * scores['object'] +
                           text_weight * scores['text'] +
                           transcript_weight * scores['transcript'])

        # Deduplicate by keeping highest-confidence entry per key
        unique_objects: dict = {}
        for obj in all_matched_objects:
            k = obj['class_name']
            if k not in unique_objects or obj['confidence'] > unique_objects[k]['confidence']:
                unique_objects[k] = obj

        unique_texts: dict = {}
        for txt in all_matched_texts:
            k = txt['text']
            if k not in unique_texts or txt['confidence'] > unique_texts[k]['confidence']:
                unique_texts[k] = txt

        video_scores.append({
            'video': video, 'scores': scores,
            'best_clip_frame': best_clip_frame,
            'matched_objects': list(unique_objects.values()),
            'matched_texts': list(unique_texts.values()),
            'matched_transcripts': all_matched_transcripts,
        })

    video_scores.sort(key=lambda x: x['scores']['final'], reverse=True)
    video_scores = apply_softmax_and_filter(video_scores, 'final', threshold_pct)
    top_results = video_scores[:limit]

    elapsed = time.perf_counter() - search_start
    logger.success(f"Video search in {elapsed*1000:.1f}ms — {len(top_results)} results for '{query}'")

    return {
        "query": query,
        "results": [
            {
                "video_id": str(item['video'].id),
                "original_filename": item['video'].original_filename,
                "media_url": (
                    f"/media/{item['video'].media_file_id}" if item['video'].media_file_id
                    else f"/media/{item['video'].storage_url}" if item['video'].storage_url else None
                ),
                "duration_seconds": (
                    round(item['video'].duration_seconds, 2) if item['video'].duration_seconds else None
                ),
                "frame_count": item['video'].frame_count,
                "total_sampled_frames": item['video'].total_sampled_frames,
                "scores": {
                    "clip": round(item['scores']['clip'], 4),
                    "object": round(item['scores']['object'], 4),
                    "text": round(item['scores']['text'], 4),
                    "transcript": round(item['scores']['transcript'], 4),
                    "final": round(item['scores']['final'], 4),
                    "relevance_score": item['scores'].get('relevance_score', 0.0),
                    "relevance_pct": item['scores'].get('relevance_pct', 0.0),
                },
                "best_matching_frame": {
                    "frame_id": str(item['best_clip_frame'].id),
                    "frame_number": item['best_clip_frame'].frame_number,
                    "timestamp_seconds": round(item['best_clip_frame'].timestamp_seconds, 2),
                    "frames_represented": item['best_clip_frame'].frames_represented,
                    "image_url": (
                        f"/videos/{item['video'].id}/frames/{item['best_clip_frame'].id}/image"
                    ),
                } if item['best_clip_frame'] else None,
                "matched_objects": item['matched_objects'][:10],
                "matched_texts": item['matched_texts'][:5],
                "matched_transcripts": item['matched_transcripts'][:5],
            }
            for item in top_results
        ],
        "total_results": len(top_results),
        "search_time_ms": round(elapsed * 1000, 1),
        "weights": weights,
    }
