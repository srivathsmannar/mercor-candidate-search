#!/usr/bin/env python3
"""
Example of indexing resumes from a directory and saving the index.
"""

import sys
from pathlib import Path

# Add parent directory to path to import src modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.search_engine import CandidateSearchEngine
from src.config import settings
from loguru import logger

# Configure logger
logger.remove()
logger.add(sys.stderr, level="INFO")


def main():
    """Index resumes from directory and save."""
    
    print("=" * 80)
    print("Mercor Candidate Search System - Resume Indexing")
    print("=" * 80)
    print()
    
    # Initialize search engine
    print("Initializing search engine...")
    engine = CandidateSearchEngine()
    print()
    
    # Set resume directory
    resume_dir = settings.resume_dir
    print(f"Resume directory: {resume_dir}")
    
    # Check if directory exists
    if not resume_dir.exists():
        print(f"\n⚠️  Resume directory does not exist: {resume_dir}")
        print(f"Creating directory...")
        resume_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n📝 Please add resume files to {resume_dir}")
        print("Supported formats: .pdf, .docx, .txt, .json")
        return
    
    # Check for resume files
    resume_files = list(resume_dir.iterdir())
    if not resume_files:
        print(f"\n⚠️  No files found in {resume_dir}")
        print(f"\n📝 Please add resume files to {resume_dir}")
        print("Supported formats: .pdf, .docx, .txt, .json")
        return
    
    print(f"Found {len(resume_files)} files in directory")
    print()
    
    # Index resumes
    print("Processing and indexing resumes...")
    num_indexed = engine.index_from_directory(resume_dir)
    print()
    
    if num_indexed == 0:
        print("⚠️  No candidates were successfully indexed")
        return
    
    print(f"✅ Successfully indexed {num_indexed} candidates")
    print()
    
    # Save index
    print(f"Saving index to {settings.vector_store_path}...")
    engine.save_index()
    print("✅ Index saved successfully")
    print()
    
    # Display statistics
    print("=" * 80)
    print("Index Statistics")
    print("=" * 80)
    stats = engine.get_stats()
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    print()
    print("=" * 80)
    print("Indexing completed!")
    print("=" * 80)
    print()
    print("You can now load this index in your search applications using:")
    print("  engine.load_index()")


if __name__ == "__main__":
    main()

