"""
Embedding generation for resumes and queries using Sentence Transformers.
"""

import numpy as np
from typing import List, Union, Optional
from sentence_transformers import SentenceTransformer
from loguru import logger

from .config import settings


class EmbeddingGenerator:
    """Generate embeddings for text using sentence transformers."""
    
    def __init__(self, model_name: Optional[str] = None):
        """Initialize the embedding generator.
        
        Args:
            model_name: Name of the sentence transformer model to use.
        """
        self.model_name = model_name or settings.embedding_model
        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        logger.info(f"Model loaded successfully. Embedding dimension: {self.embedding_dim}")
    
    def encode(
        self, 
        texts: Union[str, List[str]], 
        batch_size: int = 32,
        show_progress: bool = False,
        normalize: bool = True
    ) -> np.ndarray:
        """Encode text(s) into embeddings.
        
        Args:
            texts: Single text or list of texts to encode.
            batch_size: Batch size for encoding.
            show_progress: Whether to show progress bar.
            normalize: Whether to normalize embeddings.
            
        Returns:
            Numpy array of embeddings.
        """
        if isinstance(texts, str):
            texts = [texts]
        
        logger.debug(f"Encoding {len(texts)} texts")
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def encode_resume(self, resume_text: str, normalize: bool = True) -> np.ndarray:
        """Encode a single resume.
        
        Args:
            resume_text: The resume text to encode.
            normalize: Whether to normalize the embedding.
            
        Returns:
            Numpy array of the embedding.
        """
        return self.encode(resume_text, normalize=normalize)[0]
    
    def encode_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """Encode a search query.
        
        Args:
            query: The query text to encode.
            normalize: Whether to normalize the embedding.
            
        Returns:
            Numpy array of the embedding.
        """
        return self.encode(query, normalize=normalize)[0]
    
    def compute_similarity(
        self, 
        embedding1: np.ndarray, 
        embedding2: np.ndarray
    ) -> float:
        """Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding.
            embedding2: Second embedding.
            
        Returns:
            Cosine similarity score between 0 and 1.
        """
        # Ensure embeddings are normalized
        embedding1_norm = embedding1 / (np.linalg.norm(embedding1) + 1e-8)
        embedding2_norm = embedding2 / (np.linalg.norm(embedding2) + 1e-8)
        
        similarity = np.dot(embedding1_norm, embedding2_norm)
        return float(similarity)
    
    def compute_similarities(
        self, 
        query_embedding: np.ndarray, 
        candidate_embeddings: np.ndarray
    ) -> np.ndarray:
        """Compute cosine similarities between a query and multiple candidates.
        
        Args:
            query_embedding: Query embedding of shape (embedding_dim,).
            candidate_embeddings: Candidate embeddings of shape (n_candidates, embedding_dim).
            
        Returns:
            Array of similarity scores of shape (n_candidates,).
        """
        # Normalize embeddings
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        candidates_norm = candidate_embeddings / (
            np.linalg.norm(candidate_embeddings, axis=1, keepdims=True) + 1e-8
        )
        
        # Compute dot product
        similarities = np.dot(candidates_norm, query_norm)
        return similarities


# Global embedding generator instance
_embedding_generator: Optional[EmbeddingGenerator] = None


def get_embedding_generator() -> EmbeddingGenerator:
    """Get or create the global embedding generator instance."""
    global _embedding_generator
    if _embedding_generator is None:
        _embedding_generator = EmbeddingGenerator()
    return _embedding_generator

