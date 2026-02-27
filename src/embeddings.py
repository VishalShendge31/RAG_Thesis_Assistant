"""
Embedding generation module
"""
from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np
from loguru import logger
import torch

from .config import config


class EmbeddingModel:
    """Wrapper for embedding model"""
    
    def __init__(self):
        """Initialize embedding model"""
        logger.info(f"Loading embedding model: {config.embedding.model_name}")
        
        self.model = SentenceTransformer(
            config.embedding.model_name,
            device=config.embedding.device
        )
        
        self.dimension = config.embedding.dimension
        
        logger.info(f"Embedding model loaded on {config.embedding.device}")
        logger.info(f"Embedding dimension: {self.dimension}")
    
    def encode(
        self, 
        texts: List[str], 
        batch_size: int = 32,
        show_progress: bool = False
    ) -> np.ndarray:
        """
        Encode texts to embeddings
        
        Args:
            texts: List of text strings
            batch_size: Batch size for encoding
            show_progress: Show progress bar
        
        Returns:
            numpy array of embeddings
        """
        if not texts:
            return np.array([])
        
        logger.debug(f"Encoding {len(texts)} texts")
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True  # Normalize for cosine similarity
        )
        
        return embeddings
    
    def encode_single(self, text: str) -> np.ndarray:
        """Encode single text"""
        return self.encode([text])[0]


# Global embedding model instance

_embedding_model = None


def get_embedding_model() -> EmbeddingModel:
    """Get or create global embedding model instance"""
    global _embedding_model
    
    if _embedding_model is None:
        _embedding_model = EmbeddingModel()
    
    return _embedding_model


if __name__ == "__main__":
    # Test embedding model
    model = get_embedding_model()
    
    test_texts = [
        "This is a test sentence.",
        "Another test sentence with different content.",
        "Machine learning and artificial intelligence."
    ]
    
    embeddings = model.encode(test_texts)
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"First embedding: {embeddings[0][:10]}...")
    
    # Test similarity
    from numpy import dot
    from numpy.linalg import norm
    
    sim = dot(embeddings[0], embeddings[1]) / (norm(embeddings[0]) * norm(embeddings[1]))
    print(f"Similarity between text 0 and 1: {sim:.4f}")