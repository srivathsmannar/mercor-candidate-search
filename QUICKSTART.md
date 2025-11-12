# Quick Start Guide

Get up and running with the Mercor Candidate Search System in 5 minutes!

## Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) OpenAI API key for RAG features

## Installation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

This will install all necessary packages including:
- Sentence transformers for embeddings
- FAISS for vector search
- PyTorch for deep learning
- OpenAI for RAG features
- And more...

### 2. (Optional) Configure OpenAI API

If you want to use RAG features (AI-generated explanations):

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your OpenAI API key
# OPENAI_API_KEY=sk-your-key-here
```

**Note:** The system works perfectly without OpenAI - you just won't get AI-generated explanations.

## Run Your First Search

### Option 1: Try the Basic Example (Recommended)

The easiest way to see the system in action:

```bash
python examples/basic_search.py
```

This will:
1. Load 5 sample candidates
2. Index them in the search engine
3. Run 5 different search queries
4. Display ranked results

**Expected output:**
```
================================================================================
Mercor Candidate Search System - Basic Example
================================================================================

Initializing search engine...
Loading sample candidates from examples/sample_candidates.json...
Loaded 5 sample candidates

Indexing candidates...

================================================================================
Search #1: Senior machine learning engineer with NLP experience
================================================================================

Found 3 candidates (search time: 245.32ms)

Rank #1
  Name: Sarah Chen
  Title: Senior Machine Learning Engineer
  Score: 0.8234
  Skills: Python, TensorFlow, PyTorch, Machine Learning, Deep Learning
  Matched Sections: skills, title, experience
...
```

### Option 2: Try Advanced Features

If you've configured OpenAI:

```bash
python examples/advanced_search.py
```

This demonstrates:
- AI-generated match explanations
- Filtered searches
- Query suggestions
- Candidate pool summaries

### Option 3: Index Your Own Resumes

1. **Add resume files** to `data/resumes/` directory:
   - Supported formats: `.pdf`, `.docx`, `.txt`, `.json`

2. **Run the indexing script**:
   ```bash
   python examples/index_resumes.py
   ```

3. **Use the indexed data** in your own scripts:
   ```python
   from src.search_engine import CandidateSearchEngine
   from src.models import SearchQuery
   
   # Create engine and load saved index
   engine = CandidateSearchEngine()
   engine.load_index()
   
   # Search!
   query = SearchQuery(query="Python developer", top_k=5)
   results = engine.search(query)
   
   for result in results.results:
       print(f"{result.rank}. {result.candidate.name} - {result.score:.4f}")
   ```

## API Server (Optional)

Run as a REST API service:

```bash
python api_server.py --host 0.0.0.0 --port 8000
```

Then access the API:

```bash
# Search for candidates
curl -X POST "http://localhost:8000/api/v1/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "senior software engineer with Python",
    "top_k": 5,
    "use_reranking": true
  }'

# Check health
curl "http://localhost:8000/health"

# Get stats
curl "http://localhost:8000/api/v1/stats"
```

Interactive API documentation: http://localhost:8000/docs

## Understanding the Results

### Search Scores

- **0.9 - 1.0**: Excellent match - candidate is highly relevant
- **0.7 - 0.9**: Good match - strong alignment with query
- **0.5 - 0.7**: Moderate match - some relevant skills/experience
- **< 0.5**: Weak match - limited relevance

### Matched Sections

Shows which parts of the resume matched:
- `skills`: Technical skills matched
- `title`: Job title matched
- `experience`: Work experience matched
- `summary`: Profile summary matched
- `education`: Educational background matched

## Common Use Cases

### 1. Find Candidates by Skills

```python
from src.models import SearchQuery

query = SearchQuery(
    query="machine learning engineer",
    filters={'skills': ['Python', 'TensorFlow']},
    top_k=10
)
```

### 2. Find Senior Candidates

```python
query = SearchQuery(
    query="software engineer",
    filters={
        'experience_level': 'senior',
        'min_years_experience': 5
    },
    top_k=10
)
```

### 3. Find Remote-Friendly Candidates

```python
query = SearchQuery(
    query="full stack developer",
    filters={'remote_preference': True},
    top_k=10
)
```

### 4. Get AI Explanations

```python
query = SearchQuery(
    query="data scientist with statistics background",
    use_rag=True,  # Enable AI explanations
    top_k=5
)
```

## Tips for Better Results

### 1. **Be Specific in Queries**
- ❌ "engineer"
- ✅ "senior backend engineer with microservices experience"

### 2. **Use Re-ranking for Quality**
- Re-ranking improves relevance by ~30-40%
- Adds ~200ms latency but worth it for quality

### 3. **Combine Filters Wisely**
- Don't over-filter - you might miss good candidates
- Use filters for must-have requirements only

### 4. **Try Query Variations**
- "ML engineer" vs "machine learning engineer"
- "full stack" vs "fullstack" vs "full-stack"
- The system handles many variations automatically

## Troubleshooting

### Issue: "No module named 'src'"

**Solution:** Run scripts from the project root:
```bash
cd "Mercor Search Reranking Scheme"
python examples/basic_search.py
```

### Issue: "CUDA out of memory"

**Solution:** Models are CPU-only by default. If you have CUDA issues:
```bash
pip uninstall torch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### Issue: "OpenAI API error"

**Solution:** 
1. Check your API key in `.env`
2. Or disable RAG: `use_rag=False`

### Issue: "Slow search performance"

**Solutions:**
- Disable re-ranking: `use_reranking=False` (2-3x faster)
- Disable RAG: `use_rag=False` (10x faster)
- Reduce `top_k_retrieval` in config

### Issue: "Poor search results"

**Solutions:**
1. Enable re-ranking (if disabled)
2. Try rephrasing your query
3. Use more specific technical terms
4. Check if candidates are properly indexed

## Next Steps

1. **Read the full README**: `README.md`
2. **Study the architecture**: `ARCHITECTURE.md`
3. **Customize for your needs**:
   - Change embedding models (`src/config.py`)
   - Add custom filters (`src/search_engine.py`)
   - Improve resume parsing (`src/resume_processor.py`)
4. **Deploy to production**:
   - Set up the API server
   - Add authentication
   - Configure monitoring
   - Use production-grade vector store

## Getting Help

- Check existing issues on GitHub
- Read the documentation
- Review example scripts
- Check logs in `logs/` directory

## Example: Complete Python Script

Here's a complete example you can run:

```python
#!/usr/bin/env python3
"""My first candidate search script."""

from src.search_engine import CandidateSearchEngine
from src.models import SearchQuery, CandidateResume

# Initialize
engine = CandidateSearchEngine()

# Add a candidate
candidate = CandidateResume(
    candidate_id="test_001",
    name="John Doe",
    title="Senior Python Developer",
    skills=["Python", "Django", "PostgreSQL"],
    summary="Experienced Python developer with 7 years in web development"
)

# Index the candidate
engine.index_candidates([candidate])

# Search
query = SearchQuery(
    query="Python developer with database experience",
    top_k=1,
    use_reranking=True
)

response = engine.search(query)

# Display results
for result in response.results:
    print(f"Found: {result.candidate.name}")
    print(f"Score: {result.score:.4f}")
    print(f"Title: {result.candidate.title}")
```

Save as `my_search.py` and run:
```bash
python my_search.py
```

---

**Happy Searching! 🚀**

For more advanced usage, see `README.md` and `ARCHITECTURE.md`.

