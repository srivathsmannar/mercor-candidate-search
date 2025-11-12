"""
Main search engine that combines retrieval, re-ranking, and RAG.
"""

import time
from typing import List, Optional, Dict, Any
from pathlib import Path

from loguru import logger

from .models import (
    CandidateResume,
    SearchQuery,
    SearchResult,
    SearchResponse
)
from .embeddings import get_embedding_generator, EmbeddingGenerator
from .vector_store import VectorStore, create_vector_store
from .reranker import get_reranker, Reranker
from .query_processor import get_query_processor, QueryProcessor
from .resume_processor import ResumeProcessor
from .config import settings


class CandidateSearchEngine:
    """Main search engine for candidate retrieval and ranking."""
    
    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        embedding_generator: Optional[EmbeddingGenerator] = None,
        reranker: Optional[Reranker] = None,
        query_processor: Optional[QueryProcessor] = None
    ):
        """Initialize the search engine.
        
        Args:
            vector_store: Vector store instance.
            embedding_generator: Embedding generator instance.
            reranker: Reranker instance.
            query_processor: Query processor instance.
        """
        logger.info("Initializing Candidate Search Engine")
        
        self.embedding_generator = embedding_generator or get_embedding_generator()
        self.vector_store = vector_store or create_vector_store(
            embedding_dim=self.embedding_generator.embedding_dim
        )
        self.reranker = reranker or get_reranker()
        self.query_processor = query_processor or get_query_processor()
        self.resume_processor = ResumeProcessor()
        
        logger.info("Search engine initialized successfully")
    
    def index_candidates(
        self,
        candidates: List[CandidateResume],
        batch_size: int = 32
    ) -> None:
        """Index candidates into the vector store.
        
        Args:
            candidates: List of candidate resumes to index.
            batch_size: Batch size for embedding generation.
        """
        if not candidates:
            logger.warning("No candidates to index")
            return
        
        logger.info(f"Indexing {len(candidates)} candidates")
        
        # Generate searchable text for each candidate
        texts = [candidate.to_searchable_text() for candidate in candidates]
        
        # Generate embeddings
        logger.info("Generating embeddings...")
        embeddings = self.embedding_generator.encode(
            texts,
            batch_size=batch_size,
            show_progress=True
        )
        
        # Add to vector store
        logger.info("Adding to vector store...")
        self.vector_store.add_candidates(candidates, embeddings)
        
        logger.info(f"Successfully indexed {len(candidates)} candidates")
    
    def index_from_directory(self, directory: Path) -> int:
        """Index all resumes from a directory.
        
        Args:
            directory: Directory containing resume files.
            
        Returns:
            Number of candidates successfully indexed.
        """
        logger.info(f"Processing resumes from directory: {directory}")
        
        # Process all resume files
        candidates = self.resume_processor.batch_process(directory)
        
        if not candidates:
            logger.warning("No candidates processed from directory")
            return 0
        
        # Index the candidates
        self.index_candidates(candidates)
        
        return len(candidates)
    
    def search(
        self,
        query: SearchQuery
    ) -> SearchResponse:
        """Search for candidates matching the query.
        
        Args:
            query: Search query object.
            
        Returns:
            SearchResponse with ranked results.
        """
        start_time = time.time()
        
        logger.info(f"Processing search query: '{query.query}'")
        
        # Process and expand query
        processed_query = self.query_processor.process_query(query.query)
        
        # Generate query embedding
        query_embedding = self.embedding_generator.encode_query(processed_query)
        
        # Retrieve initial candidates from vector store
        top_k_retrieval = min(
            settings.top_k_retrieval,
            len(self.vector_store.get_all_candidates())
        )
        
        candidate_ids, retrieval_scores = self.vector_store.search(
            query_embedding,
            top_k=top_k_retrieval
        )
        
        logger.info(f"Retrieved {len(candidate_ids)} candidates from vector store")
        
        # Get full candidate objects
        candidates = [
            self.vector_store.get_candidate(cid)
            for cid in candidate_ids
        ]
        candidates = [c for c in candidates if c is not None]
        
        if not candidates:
            logger.warning("No candidates found")
            return SearchResponse(
                query=query.query,
                results=[],
                total_candidates=0,
                search_time_ms=0.0
            )
        
        # Apply filters if any
        if query.filters:
            candidates, retrieval_scores = self._apply_filters(
                candidates,
                retrieval_scores,
                query.filters
            )
        
        # Apply minimum score threshold
        if query.min_score is not None:
            filtered = [
                (c, s) for c, s in zip(candidates, retrieval_scores)
                if s >= query.min_score
            ]
            if filtered:
                candidates, retrieval_scores = zip(*filtered)
                candidates = list(candidates)
                retrieval_scores = list(retrieval_scores)
            else:
                candidates = []
                retrieval_scores = []
        
        # Re-rank if enabled
        if query.use_reranking and candidates:
            logger.info("Re-ranking results...")
            candidates, reranked_scores, _ = self.reranker.rerank(
                query=processed_query,
                candidates=candidates,
                candidate_scores=retrieval_scores,
                top_k=query.top_k
            )
        else:
            # Just take top_k without reranking
            candidates = candidates[:query.top_k]
            reranked_scores = retrieval_scores[:query.top_k]
        
        # Create search results
        results = []
        for rank, (candidate, score) in enumerate(zip(candidates, reranked_scores), 1):
            result = SearchResult(
                candidate_id=candidate.candidate_id,
                candidate=candidate,
                score=score,
                rank=rank,
                matched_sections=self._extract_matched_sections(candidate, processed_query)
            )
            results.append(result)
        
        # Calculate search time
        search_time_ms = (time.time() - start_time) * 1000
        
        logger.info(f"Search completed in {search_time_ms:.2f}ms. Returning {len(results)} results")
        
        return SearchResponse(
            query=query.query,
            results=results,
            total_candidates=len(results),
            search_time_ms=search_time_ms,
            metadata={
                'retrieval_count': len(candidate_ids),
                'reranking_enabled': query.use_reranking,
            }
        )
    
    def _apply_filters(
        self,
        candidates: List[CandidateResume],
        scores: List[float],
        filters: Dict[str, Any]
    ) -> tuple[List[CandidateResume], List[float]]:
        """Apply filters to candidates.
        
        Args:
            candidates: List of candidates.
            scores: List of scores.
            filters: Dictionary of filters to apply.
            
        Returns:
            Filtered candidates and scores.
        """
        filtered = []
        filtered_scores = []
        
        for candidate, score in zip(candidates, scores):
            # Check each filter
            matches = True
            
            if 'skills' in filters:
                required_skills = set(s.lower() for s in filters['skills'])
                candidate_skills = set(s.lower() for s in candidate.skills)
                if not required_skills.issubset(candidate_skills):
                    matches = False
            
            if 'experience_level' in filters:
                if candidate.experience_level != filters['experience_level']:
                    matches = False
            
            if 'min_years_experience' in filters:
                if not candidate.years_of_experience or \
                   candidate.years_of_experience < filters['min_years_experience']:
                    matches = False
            
            if 'location' in filters:
                if not candidate.location or \
                   filters['location'].lower() not in candidate.location.lower():
                    matches = False
            
            if matches:
                filtered.append(candidate)
                filtered_scores.append(score)
        
        logger.info(f"Filtered from {len(candidates)} to {len(filtered)} candidates")
        
        return filtered, filtered_scores
    
    def _extract_matched_sections(
        self,
        candidate: CandidateResume,
        query: str
    ) -> List[str]:
        """Extract sections of the resume that match the query.
        
        Args:
            candidate: Candidate resume.
            query: Search query.
            
        Returns:
            List of matched section names.
        """
        matched = []
        query_lower = query.lower()
        
        # Check skills
        if any(skill.lower() in query_lower for skill in candidate.skills):
            matched.append("skills")
        
        # Check title
        if candidate.title and query_lower in candidate.title.lower():
            matched.append("title")
        
        # Check summary
        if candidate.summary and query_lower in candidate.summary.lower():
            matched.append("summary")
        
        # Check experience
        for exp in candidate.work_experience:
            if query_lower in exp.position.lower() or \
               query_lower in exp.company.lower():
                matched.append("experience")
                break
        
        return matched
    
    def save_index(self, path: Optional[Path] = None) -> None:
        """Save the vector store index to disk.
        
        Args:
            path: Path to save the index. Defaults to settings.vector_store_path.
        """
        path = path or settings.vector_store_path
        logger.info(f"Saving index to {path}")
        self.vector_store.save(path)
        logger.info("Index saved successfully")
    
    def load_index(self, path: Optional[Path] = None) -> None:
        """Load the vector store index from disk.
        
        Args:
            path: Path to load the index from. Defaults to settings.vector_store_path.
        """
        path = path or settings.vector_store_path
        logger.info(f"Loading index from {path}")
        self.vector_store.load(path)
        logger.info("Index loaded successfully")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the search engine.
        
        Returns:
            Dictionary of statistics.
        """
        all_candidates = self.vector_store.get_all_candidates()
        
        stats = {
            'total_candidates': len(all_candidates),
            'embedding_model': self.embedding_generator.model_name,
            'reranker_model': self.reranker.model_name,
            'vector_store_type': type(self.vector_store).__name__,
        }
        
        return stats

