#!/usr/bin/env python3
"""
Advanced example demonstrating RAG, filters, and advanced features.
"""

import sys
import json
from pathlib import Path

# Add parent directory to path to import src modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.search_engine import CandidateSearchEngine
from src.models import SearchQuery, CandidateResume
from src.rag import get_rag_enhancer
from loguru import logger

# Configure logger
logger.remove()
logger.add(sys.stderr, level="INFO")


def main():
    """Run advanced search example with RAG."""
    
    print("=" * 80)
    print("Mercor Candidate Search System - Advanced Example with RAG")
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
    
    # Example 1: Search with RAG enhancement
    print("\n" + "=" * 80)
    print("Example 1: Search with RAG Enhancement")
    print("=" * 80)
    
    query_text = "Machine learning engineer with deep learning and NLP experience"
    print(f"\nQuery: {query_text}")
    
    query = SearchQuery(
        query=query_text,
        top_k=3,
        use_reranking=True,
        use_rag=True
    )
    
    response = engine.search(query)
    
    # Get RAG enhancer
    rag = get_rag_enhancer()
    
    # Enhance results with explanations
    if rag.client:
        print("\nEnhancing results with AI-generated explanations...")
        enhanced_results = rag.enhance_results(
            query=query_text,
            results=response.results,
            max_results=3
        )
        
        print(f"\nTop {len(enhanced_results)} candidates:")
        for result in enhanced_results:
            print(f"\n{'─' * 80}")
            print(f"Rank #{result.rank}: {result.candidate.name}")
            print(f"Title: {result.candidate.title}")
            print(f"Score: {result.score:.4f}")
            if result.explanation:
                print(f"\nWhy this candidate matches:")
                print(f"  {result.explanation}")
    else:
        print("\n⚠️  OpenAI API key not configured. Skipping RAG enhancement.")
        print("Set OPENAI_API_KEY environment variable to enable RAG features.")
    
    # Example 2: Search with filters
    print("\n\n" + "=" * 80)
    print("Example 2: Search with Filters")
    print("=" * 80)
    
    query_text = "Software engineer"
    print(f"\nQuery: {query_text}")
    print("Filters: skills=['Python', 'AWS'], min_years_experience=4")
    
    query = SearchQuery(
        query=query_text,
        top_k=5,
        filters={
            'skills': ['Python', 'AWS'],
            'min_years_experience': 4
        },
        use_reranking=True,
        use_rag=False
    )
    
    response = engine.search(query)
    
    print(f"\nFound {response.total_candidates} candidates matching filters:")
    for result in response.results:
        print(f"\n  • {result.candidate.name} ({result.candidate.title})")
        print(f"    Experience: {result.candidate.years_of_experience} years")
        print(f"    Skills: {', '.join(result.candidate.skills[:6])}")
        print(f"    Score: {result.score:.4f}")
    
    # Example 3: Query suggestions
    if rag.client:
        print("\n\n" + "=" * 80)
        print("Example 3: Query Suggestions")
        print("=" * 80)
        
        original_query = "backend developer"
        print(f"\nOriginal query: {original_query}")
        print("\nGenerating alternative query suggestions...")
        
        suggestions = rag.generate_query_suggestions(original_query, num_suggestions=3)
        
        if suggestions:
            print("\nSuggested queries:")
            for i, suggestion in enumerate(suggestions, 1):
                print(f"  {i}. {suggestion}")
    
    # Example 4: Candidate pool summary
    if rag.client:
        print("\n\n" + "=" * 80)
        print("Example 4: Candidate Pool Summary")
        print("=" * 80)
        
        query_text = "experienced software engineer"
        print(f"\nQuery: {query_text}")
        
        query = SearchQuery(query=query_text, top_k=5, use_reranking=True)
        response = engine.search(query)
        
        print("\nGenerating summary of candidate pool...")
        
        candidates_list = [result.candidate for result in response.results]
        summary = rag.summarize_candidates(
            query=query_text,
            candidates=candidates_list,
            top_k=5
        )
        
        if summary:
            print("\nCandidate Pool Summary:")
            print(f"  {summary}")
    
    print("\n\n" + "=" * 80)
    print("Advanced example completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()

