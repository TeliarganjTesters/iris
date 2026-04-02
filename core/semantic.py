import os
import numpy as np
from loguru import logger
import torch

YOLO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", 
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", 
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", 
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", 
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", 
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", 
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", 
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", 
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", 
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]

CACHE_FILE = "yolo_classes_embeddings.npy"

def init_semantic_model(app_state):
    """
    Initializes the semantic model and the fast embedding lookup matrix for YOLO classes.
    Loaded into 'app_state.semantic_model' and 'app_state.semantic_matrix'.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        logger.error("sentence-transformers not installed. Skipping Semantic Bridge initialization.")
        return

    logger.info("Loading paraphrase-multilingual-MiniLM-L12-v2...")
    # This automatically uses GPU if available
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    app_state.semantic_model = model

    # Check for cache
    if os.path.exists(CACHE_FILE):
        logger.info(f"Loading cached YOLO class embeddings from {CACHE_FILE}...")
        class_embeddings = np.load(CACHE_FILE)
    else:
        logger.info("Computing embeddings for 80 YOLO classes...")
        # Get embeddings: returns numpy array by default
        class_embeddings = model.encode(YOLO_CLASSES, convert_to_numpy=True)
        # Normalize the embeddings for cosine similarity via dot product
        norms = np.linalg.norm(class_embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        norms[norms == 0] = 1
        class_embeddings = class_embeddings / norms
        
        # Cache it
        np.save(CACHE_FILE, class_embeddings)
        logger.info(f"Saved 80 YOLO class embeddings to {CACHE_FILE}.")

    app_state.semantic_matrix = class_embeddings
    app_state.yolo_classes = YOLO_CLASSES
    logger.success("Semantic Bridge initialized successfully!")

def get_semantic_classes(query: str, request, threshold: float = 0.80) -> list[str]:
    """
    Returns a list of YOLO COCO class names that semantically match the query string.
    """
    if not hasattr(request.app.state, 'semantic_model') or not hasattr(request.app.state, 'semantic_matrix'):
        return []

    model = request.app.state.semantic_model
    class_matrix = request.app.state.semantic_matrix
    
    # Encode user query
    query_vector = model.encode([query], convert_to_numpy=True)
    
    # Normalize query vector
    q_norm = np.linalg.norm(query_vector, axis=1, keepdims=True)
    q_norm[q_norm == 0] = 1
    query_vector = query_vector / q_norm
    
    # Compute dot product (since vectors are normalized, this is cosine similarity)
    # query_vector shape: (1, 384)
    # class_matrix shape: (80, 384)
    # similarity_scores shape: (1, 80)
    similarity_scores = np.dot(query_vector, class_matrix.T)[0]
    
    # Find indices > threshold
    matched_indices = np.where(similarity_scores > threshold)[0]
    
    matched_classes = [YOLO_CLASSES[i] for i in matched_indices]
    
    if matched_classes:
        logger.debug(f"Semantic Bridge matched: '{query}' -> {matched_classes}")
        
    return matched_classes
