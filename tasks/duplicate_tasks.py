"""
Celery task for duplicate image detection.
Uses pre-computed SHA-256 hashes (Tier 1) and EfficientNet-B0 embeddings
(Tier 2) stored in the database — no re-downloading or re-processing needed.
"""
import json
import time
import uuid
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
from loguru import logger
from sklearn.cluster import AgglomerativeClustering
from sqlalchemy import select, func

from celery_app import celery
from database import SyncSession
from models import Image, DuplicateEmbedding

# Redis client for caching scan results
import redis
import os

_redis: Optional[redis.Redis] = None


def _get_redis() -> redis.Redis:
    """Return a cached Redis connection."""
    global _redis
    if _redis is None:
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        _redis = redis.from_url(redis_url, decode_responses=True)
    return _redis


RESULT_TTL = 3600  # 1 hour


@celery.task(bind=True, max_retries=2, default_retry_delay=30)
def detect_duplicates(self, user_id: str, threshold: float = 0.85):
    """
    Run 2-tier duplicate detection for a user's image library.

    Tier 1: Group byte-identical images via pre-computed SHA-256 hashes.
    Tier 2: Cluster visually similar images via EfficientNet-B0 embeddings
             and Agglomerative Clustering.

    Results are stored in Redis for retrieval by the API.
    """
    logger.info(f"[Duplicates] Starting scan for user {user_id} (threshold={threshold})")
    scan_start = time.time()

    r = _get_redis()
    cache_key = f"duplicates:{user_id}"

    # Mark as in-progress
    r.set(cache_key, json.dumps({"status": "processing"}), ex=RESULT_TTL)

    db = SyncSession()

    try:
        user_uuid = uuid.UUID(user_id)

        # ── Load all completed images for this user ────────────
        result = db.execute(
            select(
                Image.id,
                Image.original_filename,
                Image.storage_url,
                Image.thumbnail_url,
                Image.file_size,
                Image.sha256_hash,
                Image.created_at,
            )
            .where(
                Image.user_id == user_uuid,
                Image.processing_status == "completed",
            )
        )
        rows = result.all()

        if not rows:
            _store_empty_result(r, cache_key, threshold, scan_start)
            return

        # Build lookup
        image_map: Dict[uuid.UUID, dict] = {}
        for row in rows:
            image_map[row.id] = {
                "id": str(row.id),
                "original_filename": row.original_filename,
                "media_url": f"/media/{row.storage_url}" if row.storage_url else None,
                "thumbnail_url": f"/media/{row.thumbnail_url}" if row.thumbnail_url else None,
                "file_size": row.file_size,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }

        total_scanned = len(rows)
        clusters: List[dict] = []
        cluster_id = 0

        # ── Tier 1: Exact duplicates (SHA-256) ─────────────────
        hash_groups: Dict[str, List[uuid.UUID]] = defaultdict(list)
        images_without_hash: List[uuid.UUID] = []

        for row in rows:
            if row.sha256_hash:
                hash_groups[row.sha256_hash].append(row.id)
            else:
                images_without_hash.append(row.id)

        exact_dup_ids: set = set()
        for sha_hash, img_ids in hash_groups.items():
            if len(img_ids) >= 2:
                cluster_id += 1
                clusters.append({
                    "cluster_id": cluster_id,
                    "type": "exact_duplicate",
                    "count": len(img_ids),
                    "images": [image_map[iid] for iid in img_ids],
                })
                exact_dup_ids.update(img_ids)

        logger.info(
            f"[Duplicates] Tier 1: {len([c for c in clusters if c['type'] == 'exact_duplicate'])} "
            f"exact duplicate group(s)"
        )

        # ── Tier 2: Semantic similarity (EfficientNet) ─────────
        # Get IDs of images NOT already in an exact-duplicate cluster
        # (keep one representative from each exact cluster + all unique images)
        representative_ids: set = set()
        for sha_hash, img_ids in hash_groups.items():
            if len(img_ids) >= 2:
                representative_ids.add(img_ids[0])  # keep first as representative
            else:
                representative_ids.add(img_ids[0])
        representative_ids.update(images_without_hash)

        remaining_ids = list(representative_ids)

        if len(remaining_ids) >= 2:
            # Load EfficientNet embeddings for remaining images
            emb_result = db.execute(
                select(DuplicateEmbedding.image_id, DuplicateEmbedding.embedding)
                .where(DuplicateEmbedding.image_id.in_(remaining_ids))
            )
            emb_rows = emb_result.all()

            if len(emb_rows) >= 2:
                valid_ids = []
                embeddings = []

                for emb_row in emb_rows:
                    valid_ids.append(emb_row.image_id)
                    vec = emb_row.embedding
                    if hasattr(vec, "tolist"):
                        vec = vec.tolist()
                    embeddings.append(vec)

                embeddings_np = np.array(embeddings, dtype=np.float32)

                # Cosine similarity matrix
                # Vectors are already L2-normalised, so dot product = cosine similarity
                sim_matrix = embeddings_np @ embeddings_np.T

                # Convert to distance matrix (0 = identical)
                dist_matrix = np.clip(1.0 - sim_matrix, 0.0, None)

                # Agglomerative Clustering
                distance_threshold = 1.0 - threshold
                clustering = AgglomerativeClustering(
                    n_clusters=None,
                    metric="precomputed",
                    linkage="average",
                    distance_threshold=distance_threshold,
                )
                labels = clustering.fit_predict(dist_matrix)

                # Group by cluster label
                label_groups: Dict[int, List[uuid.UUID]] = defaultdict(list)
                for img_id, label in zip(valid_ids, labels):
                    label_groups[label].append(img_id)

                for label, group_ids in label_groups.items():
                    if len(group_ids) >= 2:
                        cluster_id += 1

                        # Compute average pairwise similarity for this cluster
                        indices = [valid_ids.index(gid) for gid in group_ids]
                        pair_sims = []
                        for i in range(len(indices)):
                            for j in range(i + 1, len(indices)):
                                pair_sims.append(float(sim_matrix[indices[i], indices[j]]))
                        avg_similarity = sum(pair_sims) / len(pair_sims) if pair_sims else 0.0

                        clusters.append({
                            "cluster_id": cluster_id,
                            "type": "visually_similar",
                            "similarity_score": round(avg_similarity, 4),
                            "count": len(group_ids),
                            "images": [image_map[gid] for gid in group_ids],
                        })

                logger.info(
                    f"[Duplicates] Tier 2: "
                    f"{len([c for c in clusters if c['type'] == 'visually_similar'])} "
                    f"visually similar group(s)"
                )

        # ── Compute totals and store result ────────────────────
        total_redundant = sum(c["count"] - 1 for c in clusters)
        elapsed = time.time() - scan_start

        scan_result = {
            "status": "completed",
            "threshold": threshold,
            "scanned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "scan_time_ms": round(elapsed * 1000, 1),
            "total_images_scanned": total_scanned,
            "clusters": clusters,
            "total_clusters": len(clusters),
            "total_redundant_images": total_redundant,
        }

        r.set(cache_key, json.dumps(scan_result), ex=RESULT_TTL)
        logger.success(
            f"[Duplicates] Scan completed for user {user_id} in {elapsed:.2f}s — "
            f"{len(clusters)} cluster(s), {total_redundant} redundant image(s)"
        )

    except Exception as exc:
        logger.error(f"[Duplicates] Scan failed for user {user_id}: {exc}")
        r.set(
            cache_key,
            json.dumps({"status": "failed", "error": str(exc)}),
            ex=RESULT_TTL,
        )
        raise self.retry(exc=exc)

    finally:
        db.close()


def _store_empty_result(r, cache_key: str, threshold: float, scan_start: float):
    """Store an empty result when the user has no processable images."""
    elapsed = time.time() - scan_start
    r.set(cache_key, json.dumps({
        "status": "completed",
        "threshold": threshold,
        "scanned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scan_time_ms": round(elapsed * 1000, 1),
        "total_images_scanned": 0,
        "clusters": [],
        "total_clusters": 0,
        "total_redundant_images": 0,
    }), ex=RESULT_TTL)
