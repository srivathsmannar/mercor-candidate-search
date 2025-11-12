#!/usr/bin/env python3
"""
FastAPI server for the Mercor Candidate Search System.
Provides REST API endpoints for candidate search.
"""

from typing import List, Optional
from pathlib import Path

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
from loguru import logger

from src.search_engine import CandidateSearchEngine
from src.models import SearchQuery, SearchResponse, CandidateResume
from src.config import settings

# Configure logger
logger.add("logs/api_server.log", rotation="1 day", retention="7 days", level="INFO")

# Initialize FastAPI app
app = FastAPI(
    title="Mercor Candidate Search API",
    description="Search and rank candidates using semantic search and re-ranking",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global search engine instance
search_engine: Optional[CandidateSearchEngine] = None


# Request/Response models
class SearchRequest(BaseModel):
    """Search request model."""
    query: str
    top_k: int = 10
    use_reranking: bool = True
    use_rag: bool = False
    min_score: Optional[float] = None
    filters: dict = {}


class IndexRequest(BaseModel):
    """Index request model."""
    candidates: List[dict]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    total_candidates: int
    models: dict


@app.on_event("startup")
async def startup_event():
    """Initialize search engine on startup."""
    global search_engine
    
    logger.info("Starting up Mercor Candidate Search API")
    
    try:
        search_engine = CandidateSearchEngine()
        
        # Try to load existing index
        if settings.vector_store_path.exists():
            logger.info(f"Loading existing index from {settings.vector_store_path}")
            search_engine.load_index()
            logger.info("Index loaded successfully")
        else:
            logger.info("No existing index found. Starting with empty index.")
        
        logger.info("Search engine initialized successfully")
        
    except Exception as e:
        logger.error(f"Error initializing search engine: {e}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Save index on shutdown."""
    global search_engine
    
    logger.info("Shutting down API server")
    
    if search_engine:
        try:
            logger.info("Saving index before shutdown")
            search_engine.save_index()
            logger.info("Index saved successfully")
        except Exception as e:
            logger.error(f"Error saving index: {e}")


@app.get("/", tags=["Health"])
async def root():
    """Root endpoint."""
    return {
        "message": "Mercor Candidate Search API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "search": "/api/v1/search",
            "index": "/api/v1/index",
            "stats": "/api/v1/stats"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    if not search_engine:
        raise HTTPException(status_code=503, detail="Search engine not initialized")
    
    stats = search_engine.get_stats()
    
    return HealthResponse(
        status="healthy",
        total_candidates=stats["total_candidates"],
        models={
            "embedding": stats["embedding_model"],
            "reranker": stats["reranker_model"]
        }
    )


@app.post("/api/v1/search", response_model=SearchResponse, tags=["Search"])
async def search_candidates(request: SearchRequest):
    """
    Search for candidates matching the query.
    
    - **query**: Search query string
    - **top_k**: Number of results to return (default: 10)
    - **use_reranking**: Enable re-ranking for better results (default: True)
    - **use_rag**: Enable RAG for explanations (default: False, requires OpenAI API key)
    - **min_score**: Minimum similarity score threshold
    - **filters**: Dictionary of filters (skills, experience_level, etc.)
    """
    if not search_engine:
        raise HTTPException(status_code=503, detail="Search engine not initialized")
    
    try:
        # Create search query
        query = SearchQuery(
            query=request.query,
            top_k=request.top_k,
            use_reranking=request.use_reranking,
            use_rag=request.use_rag,
            min_score=request.min_score,
            filters=request.filters
        )
        
        # Perform search
        logger.info(f"Search request: '{request.query}' (top_k={request.top_k})")
        response = search_engine.search(query)
        
        logger.info(f"Search completed: {response.total_candidates} results in {response.search_time_ms:.2f}ms")
        
        return response
        
    except Exception as e:
        logger.error(f"Error during search: {e}")
        raise HTTPException(status_code=500, detail=f"Search error: {str(e)}")


@app.post("/api/v1/index", tags=["Index"])
async def index_candidates(request: IndexRequest, background_tasks: BackgroundTasks):
    """
    Index new candidates into the search engine.
    
    - **candidates**: List of candidate objects to index
    """
    if not search_engine:
        raise HTTPException(status_code=503, detail="Search engine not initialized")
    
    try:
        # Parse candidates
        candidates = [CandidateResume(**data) for data in request.candidates]
        
        logger.info(f"Indexing {len(candidates)} candidates")
        
        # Index candidates
        search_engine.index_candidates(candidates)
        
        # Save index in background
        background_tasks.add_task(search_engine.save_index)
        
        logger.info(f"Successfully indexed {len(candidates)} candidates")
        
        return {
            "status": "success",
            "indexed_count": len(candidates),
            "total_candidates": len(search_engine.vector_store.get_all_candidates())
        }
        
    except Exception as e:
        logger.error(f"Error during indexing: {e}")
        raise HTTPException(status_code=500, detail=f"Indexing error: {str(e)}")


@app.get("/api/v1/stats", tags=["Stats"])
async def get_stats():
    """Get search engine statistics."""
    if not search_engine:
        raise HTTPException(status_code=503, detail="Search engine not initialized")
    
    try:
        stats = search_engine.get_stats()
        return stats
        
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=f"Stats error: {str(e)}")


@app.get("/api/v1/candidates/{candidate_id}", tags=["Candidates"])
async def get_candidate(candidate_id: str):
    """Get a specific candidate by ID."""
    if not search_engine:
        raise HTTPException(status_code=503, detail="Search engine not initialized")
    
    try:
        candidate = search_engine.vector_store.get_candidate(candidate_id)
        
        if not candidate:
            raise HTTPException(status_code=404, detail=f"Candidate not found: {candidate_id}")
        
        return candidate
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting candidate: {e}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


def main():
    """Run the API server."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Mercor Candidate Search API Server")
    parser.add_argument("--host", default=settings.api_host, help="Host to bind to")
    parser.add_argument("--port", type=int, default=settings.api_port, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    
    args = parser.parse_args()
    
    logger.info(f"Starting API server on {args.host}:{args.port}")
    
    uvicorn.run(
        "api_server:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )


if __name__ == "__main__":
    main()

