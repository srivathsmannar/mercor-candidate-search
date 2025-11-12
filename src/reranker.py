"""
Re-ranking module using cross-encoder models for improved search results.
"""

from typing import List, Tuple
import numpy as np
from sentence_transformers import CrossEncoder
from loguru import logger

from .config import settings
from .models import CandidateResume


class Reranker:
    """Re-rank search results using cross-encoder models."""
    
    def __init__(self, model_name: str = None):
        """Initialize the reranker.
        
        Args:
            model_name: Name of the cross-encoder model to use.
        """
        self.model_name = model_name or settings.reranker_model
        logger.info(f"Loading reranker model: {self.model_name}")
        self.model = CrossEncoder(self.model_name)
        logger.info("Reranker model loaded successfully")
    
    def rerank(
        self,
        query: str,
        candidates: List[CandidateResume],
        candidate_scores: List[float],
        top_k: int = None
    ) -> Tuple[List[CandidateResume], List[float], List[int]]:
        """Re-rank candidates based on query-document relevance.
        
        Args:
            query: Search query.
            candidates: List of candidate resumes.
            candidate_scores: Initial retrieval scores.
            top_k: Number of top results to return after reranking.
            
        Returns:
            Tuple of (reranked_candidates, reranked_scores, original_indices)
        """
        if not candidates:
            return [], [], []
        
        logger.debug(f"Reranking {len(candidates)} candidates")
        
        # Prepare query-document pairs
        pairs = []
        for candidate in candidates:
            # Use the searchable text representation
            doc_text = candidate.to_searchable_text()
            pairs.append([query, doc_text])
        
        # Get reranking scores from cross-encoder
        rerank_scores = self.model.predict(pairs, show_progress_bar=False)
        
        # Convert to list if numpy array
        if isinstance(rerank_scores, np.ndarray):
            rerank_scores = rerank_scores.tolist()
        
        # Combine with original scores (weighted combination)
        # Give more weight to reranking scores
        alpha = 0.7  # Weight for reranking score
        combined_scores = [
            alpha * rerank_score + (1 - alpha) * retrieval_score
            for rerank_score, retrieval_score in zip(rerank_scores, candidate_scores)
        ]
        
        # Sort by combined scores
        sorted_indices = sorted(
            range(len(combined_scores)),
            key=lambda i: combined_scores[i],
            reverse=True
        )
        
        # Apply top_k limit if specified
        if top_k is not None:
            sorted_indices = sorted_indices[:top_k]
        
        # Reorder results
        reranked_candidates = [candidates[i] for i in sorted_indices]
        reranked_scores = [combined_scores[i] for i in sorted_indices]
        
        logger.debug(f"Reranking complete. Returning {len(reranked_candidates)} results")
        
        return reranked_candidates, reranked_scores, sorted_indices
    
    def score_pair(self, query: str, document: str) -> float:
        """Score a single query-document pair.
        
        Args:
            query: Query text.
            document: Document text.
            
        Returns:
            Relevance score.
        """
        score = self.model.predict([[query, document]])[0]
        return float(score)


# Global reranker instance
_reranker = None


def get_reranker() -> Reranker:
    """Get or create the global reranker instance."""
    global _reranker
    if _reranker is None:
        _reranker = Reranker()
    return _reranker

