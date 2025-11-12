#!/usr/bin/env python3
"""
Basic example of using the Mercor Candidate Search System.
"""

import sys
import json
from pathlib import Path

# Add parent directory to path to import src modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.search_engine import CandidateSearchEngine
from src.models import SearchQuery, CandidateResume
from loguru import logger

# Configure logger
logger.remove()
logger.add(sys.stderr, level="INFO")


def main():
    """Run basic search example."""
    
    print("=" * 80)
    print("Mercor Candidate Search System - Basic Example")
    print("=" * 80)
    print()
    
    # Initialize search engine
    print("Initializing search engine...")
    engine = CandidateSearchEngine()
    print()
    
    # Load sample candidates
    sample_data_path = Path(__file__).parent / "sample_candidates.json"
    print(f"Loading sample candidates from {sample_data_path}...")
    
    with open(sample_data_path, 'r') as f:
        candidates_data = json.load(f)
    
    candidates = [CandidateResume(**data) for data in candidates_data]
    print(f"Loaded {len(candidates)} sample candidates")
    print()
    
    # Index candidates
    print("Indexing candidates...")
    engine.index_candidates(candidates)
    print()
    
    # Example searches
    queries = [
        "Senior machine learning engineer with NLP experience",
        "Full stack developer with React and Node.js",
        "Data scientist with Python and statistical analysis",
        "DevOps engineer experienced in Kubernetes and AWS",
        "Junior software engineer with internship experience"
    ]
    
    for i, query_text in enumerate(queries, 1):
        print(f"\n{'=' * 80}")
        print(f"Search #{i}: {query_text}")
        print('=' * 80)
        
        # Create search query
        query = SearchQuery(
            query=query_text,
            top_k=3,
            use_reranking=True,
            use_rag=False  # Set to True if you have OpenAI API key configured
        )
        
        # Perform search
        response = engine.search(query)
        
        # Display results
        print(f"\nFound {response.total_candidates} candidates (search time: {response.search_time_ms:.2f}ms)")
        print()
        
        for result in response.results:
            print(f"Rank #{result.rank}")
            print(f"  Name: {result.candidate.name}")
            print(f"  Title: {result.candidate.title}")
            print(f"  Score: {result.score:.4f}")
            print(f"  Skills: {', '.join(result.candidate.skills[:5])}")
            if result.matched_sections:
                print(f"  Matched Sections: {', '.join(result.matched_sections)}")
            print()
    
    # Display engine statistics
    print("\n" + "=" * 80)
    print("Search Engine Statistics")
    print("=" * 80)
    stats = engine.get_stats()
    for key, value in stats.items():
        print(f"{key}: {value}")
    print()
    
    # Save index (optional)
    # print("Saving index...")
    # engine.save_index()
    # print("Index saved successfully")
    
    print("\n" + "=" * 80)
    print("Example completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()

