"""
Configuration management for the search system.
"""

import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Settings(BaseSettings):
    """Application settings."""
    
    # API Keys
    openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY")
    
    # Model Configuration
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4-turbo-preview")
    
    # Vector Store Configuration
    vector_store_type: str = os.getenv("VECTOR_STORE_TYPE", "faiss")
    vector_store_path: Path = Path(os.getenv("VECTOR_STORE_PATH", "./data/vector_store"))
    
    # Search Configuration
    top_k_retrieval: int = int(os.getenv("TOP_K_RETRIEVAL", "50"))
    top_k_reranked: int = int(os.getenv("TOP_K_RERANKED", "10"))
    similarity_threshold: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.5"))
    
    # Server Configuration
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    
    # Paths
    data_dir: Path = Path("./data")
    resume_dir: Path = Path("./data/resumes")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global settings instance
settings = Settings()

# Ensure directories exist
settings.data_dir.mkdir(exist_ok=True)
settings.resume_dir.mkdir(exist_ok=True)
settings.vector_store_path.parent.mkdir(parents=True, exist_ok=True)

