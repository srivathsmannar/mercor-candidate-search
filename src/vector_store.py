"""
Vector store implementations for storing and retrieving candidate embeddings.
Supports both FAISS and ChromaDB backends.
"""

import json
import pickle
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from abc import ABC, abstractmethod

import numpy as np
import faiss
from loguru import logger

from .models import CandidateResume
from .config import settings


class VectorStore(ABC):
    """Abstract base class for vector stores."""
    
    @abstractmethod
    def add_candidates(
        self, 
        candidates: List[CandidateResume], 
        embeddings: np.ndarray
    ) -> None:
        """Add candidates and their embeddings to the store."""
        pass
    
    @abstractmethod
    def search(
        self, 
        query_embedding: np.ndarray, 
        top_k: int = 10
    ) -> Tuple[List[str], List[float]]:
        """Search for similar candidates.
        
        Returns:
            Tuple of (candidate_ids, similarity_scores)
        """
        pass
    
    @abstractmethod
    def get_candidate(self, candidate_id: str) -> Optional[CandidateResume]:
        """Retrieve a candidate by ID."""
        pass
    
    @abstractmethod
    def save(self, path: Path) -> None:
        """Save the vector store to disk."""
        pass
    
    @abstractmethod
    def load(self, path: Path) -> None:
        """Load the vector store from disk."""
        pass
    
    @abstractmethod
    def get_all_candidates(self) -> List[CandidateResume]:
        """Get all candidates in the store."""
        pass


class FAISSVectorStore(VectorStore):
    """FAISS-based vector store for fast similarity search."""
    
    def __init__(self, embedding_dim: int = 384):
        """Initialize FAISS vector store.
        
        Args:
            embedding_dim: Dimension of the embeddings.
        """
        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatIP(embedding_dim)  # Inner product (cosine with normalized vectors)
        self.candidates: Dict[str, CandidateResume] = {}
        self.id_to_idx: Dict[str, int] = {}
        self.idx_to_id: Dict[int, str] = {}
        logger.info(f"Initialized FAISS vector store with dimension {embedding_dim}")
    
    def add_candidates(
        self, 
        candidates: List[CandidateResume], 
        embeddings: np.ndarray
    ) -> None:
        """Add candidates and their embeddings to the store.
        
        Args:
            candidates: List of candidate resumes.
            embeddings: Numpy array of embeddings, shape (n_candidates, embedding_dim).
        """
        if len(candidates) != len(embeddings):
            raise ValueError("Number of candidates must match number of embeddings")
        
        # Ensure embeddings are normalized for cosine similarity
        embeddings = embeddings.astype('float32')
        faiss.normalize_L2(embeddings)
        
        start_idx = len(self.candidates)
        
        for i, candidate in enumerate(candidates):
            idx = start_idx + i
            self.candidates[candidate.candidate_id] = candidate
            self.id_to_idx[candidate.candidate_id] = idx
            self.idx_to_id[idx] = candidate.candidate_id
        
        # Add to FAISS index
        self.index.add(embeddings)
        
        logger.info(f"Added {len(candidates)} candidates to FAISS store. Total: {len(self.candidates)}")
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        top_k: int = 10
    ) -> Tuple[List[str], List[float]]:
        """Search for similar candidates.
        
        Args:
            query_embedding: Query embedding vector.
            top_k: Number of top results to return.
            
        Returns:
            Tuple of (candidate_ids, similarity_scores)
        """
        if len(self.candidates) == 0:
            logger.warning("Vector store is empty")
            return [], []
        
        # Normalize query embedding
        query_embedding = query_embedding.astype('float32').reshape(1, -1)
        faiss.normalize_L2(query_embedding)
        
        # Search
        top_k = min(top_k, len(self.candidates))
        distances, indices = self.index.search(query_embedding, top_k)
        
        # Convert to candidate IDs and scores
        candidate_ids = []
        scores = []
        
        for idx, score in zip(indices[0], distances[0]):
            if idx in self.idx_to_id:
                candidate_ids.append(self.idx_to_id[idx])
                scores.append(float(score))
        
        return candidate_ids, scores
    
    def get_candidate(self, candidate_id: str) -> Optional[CandidateResume]:
        """Retrieve a candidate by ID."""
        return self.candidates.get(candidate_id)
    
    def get_all_candidates(self) -> List[CandidateResume]:
        """Get all candidates in the store."""
        return list(self.candidates.values())
    
    def save(self, path: Path) -> None:
        """Save the vector store to disk."""
        path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        index_path = path / "faiss_index.bin"
        faiss.write_index(self.index, str(index_path))
        
        # Save metadata
        metadata = {
            'embedding_dim': self.embedding_dim,
            'id_to_idx': self.id_to_idx,
            'idx_to_id': self.idx_to_id,
        }
        metadata_path = path / "metadata.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        
        # Save candidates
        candidates_path = path / "candidates.json"
        candidates_data = {
            cid: candidate.model_dump(mode='json')
            for cid, candidate in self.candidates.items()
        }
        with open(candidates_path, 'w', encoding='utf-8') as f:
            json.dump(candidates_data, f, indent=2, default=str)
        
        logger.info(f"Saved FAISS vector store to {path}")
    
    def load(self, path: Path) -> None:
        """Load the vector store from disk."""
        if not path.exists():
            raise FileNotFoundError(f"Vector store path not found: {path}")
        
        # Load FAISS index
        index_path = path / "faiss_index.bin"
        self.index = faiss.read_index(str(index_path))
        
        # Load metadata
        metadata_path = path / "metadata.pkl"
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        
        self.embedding_dim = metadata['embedding_dim']
        self.id_to_idx = metadata['id_to_idx']
        # Convert string keys back to int for idx_to_id
        self.idx_to_id = {int(k): v for k, v in metadata['idx_to_id'].items()}
        
        # Load candidates
        candidates_path = path / "candidates.json"
        with open(candidates_path, 'r', encoding='utf-8') as f:
            candidates_data = json.load(f)
        
        self.candidates = {
            cid: CandidateResume(**data)
            for cid, data in candidates_data.items()
        }
        
        logger.info(f"Loaded FAISS vector store from {path} with {len(self.candidates)} candidates")


class ChromaDBVectorStore(VectorStore):
    """ChromaDB-based vector store."""
    
    def __init__(self, collection_name: str = "candidates"):
        """Initialize ChromaDB vector store.
        
        Args:
            collection_name: Name of the ChromaDB collection.
        """
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
        except ImportError:
            raise ImportError("chromadb is not installed. Install with: pip install chromadb")
        
        self.collection_name = collection_name
        self.client = chromadb.Client(ChromaSettings(
            anonymized_telemetry=False,
        ))
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        self.candidates: Dict[str, CandidateResume] = {}
        logger.info(f"Initialized ChromaDB vector store with collection '{collection_name}'")
    
    def add_candidates(
        self, 
        candidates: List[CandidateResume], 
        embeddings: np.ndarray
    ) -> None:
        """Add candidates and their embeddings to the store."""
        if len(candidates) != len(embeddings):
            raise ValueError("Number of candidates must match number of embeddings")
        
        ids = [candidate.candidate_id for candidate in candidates]
        embeddings_list = embeddings.tolist()
        
        # Store metadata
        metadatas = [
            {
                'name': candidate.name,
                'title': candidate.title or '',
                'skills': ','.join(candidate.skills),
            }
            for candidate in candidates
        ]
        
        # Store documents (searchable text)
        documents = [candidate.to_searchable_text() for candidate in candidates]
        
        # Add to ChromaDB
        self.collection.add(
            ids=ids,
            embeddings=embeddings_list,
            metadatas=metadatas,
            documents=documents
        )
        
        # Store full candidate objects
        for candidate in candidates:
            self.candidates[candidate.candidate_id] = candidate
        
        logger.info(f"Added {len(candidates)} candidates to ChromaDB store")
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        top_k: int = 10
    ) -> Tuple[List[str], List[float]]:
        """Search for similar candidates."""
        if len(self.candidates) == 0:
            logger.warning("Vector store is empty")
            return [], []
        
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, len(self.candidates))
        )
        
        candidate_ids = results['ids'][0]
        # ChromaDB returns distances, convert to similarities
        distances = results['distances'][0]
        scores = [1.0 - d for d in distances]  # Convert distance to similarity
        
        return candidate_ids, scores
    
    def get_candidate(self, candidate_id: str) -> Optional[CandidateResume]:
        """Retrieve a candidate by ID."""
        return self.candidates.get(candidate_id)
    
    def get_all_candidates(self) -> List[CandidateResume]:
        """Get all candidates in the store."""
        return list(self.candidates.values())
    
    def save(self, path: Path) -> None:
        """Save the vector store to disk."""
        path.mkdir(parents=True, exist_ok=True)
        
        # Save candidates
        candidates_path = path / "candidates.json"
        candidates_data = {
            cid: candidate.model_dump(mode='json')
            for cid, candidate in self.candidates.items()
        }
        with open(candidates_path, 'w', encoding='utf-8') as f:
            json.dump(candidates_data, f, indent=2, default=str)
        
        logger.info(f"Saved ChromaDB vector store to {path}")
    
    def load(self, path: Path) -> None:
        """Load the vector store from disk."""
        if not path.exists():
            raise FileNotFoundError(f"Vector store path not found: {path}")
        
        # Load candidates
        candidates_path = path / "candidates.json"
        with open(candidates_path, 'r', encoding='utf-8') as f:
            candidates_data = json.load(f)
        
        self.candidates = {
            cid: CandidateResume(**data)
            for cid, data in candidates_data.items()
        }
        
        logger.info(f"Loaded ChromaDB vector store from {path} with {len(self.candidates)} candidates")


def create_vector_store(
    store_type: Optional[str] = None,
    embedding_dim: int = 384
) -> VectorStore:
    """Factory function to create a vector store.
    
    Args:
        store_type: Type of vector store ('faiss' or 'chromadb').
        embedding_dim: Dimension of embeddings.
        
    Returns:
        VectorStore instance.
    """
    store_type = store_type or settings.vector_store_type
    
    if store_type.lower() == 'faiss':
        return FAISSVectorStore(embedding_dim=embedding_dim)
    elif store_type.lower() == 'chromadb':
        return ChromaDBVectorStore()
    else:
        raise ValueError(f"Unsupported vector store type: {store_type}")

