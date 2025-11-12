# Architecture Documentation

## System Design Overview

The Mercor Candidate Search System is built with a modular, production-ready architecture that combines multiple AI/ML techniques for optimal candidate retrieval and ranking.

## Core Design Principles

1. **Modularity**: Each component is independent and can be swapped or upgraded
2. **Scalability**: Designed to handle thousands to millions of candidates
3. **Flexibility**: Support for multiple vector stores, models, and configurations
4. **Performance**: Optimized for fast search with multi-stage retrieval
5. **Explainability**: RAG integration for human-readable explanations

## Architecture Layers

### 1. Data Layer

#### Resume Processing
```
Resume Files (PDF, DOCX, TXT, JSON)
    ↓
ResumeProcessor
    ↓
Structured CandidateResume objects
```

**Components:**
- `ResumeProcessor`: Handles multi-format parsing
- Text extraction (pdfplumber, python-docx)
- Heuristic-based information extraction
- Batch processing support

**Extensibility:**
- Can be extended with NER models (spaCy, Hugging Face)
- Integration with commercial parsing APIs
- Custom field extractors

#### Data Models
- **CandidateResume**: Complete candidate profile
- **WorkExperience**: Job history with responsibilities
- **Education**: Academic background
- **SearchQuery**: Query parameters and filters
- **SearchResult**: Ranked result with metadata
- **SearchResponse**: Complete search response

### 2. Embedding Layer

#### Sentence Transformers
```
Text Input → Tokenization → BERT/RoBERTa → Mean Pooling → L2 Normalization → 384-dim Vector
```

**Model Details:**
- Default: `sentence-transformers/all-MiniLM-L6-v2`
- Architecture: 6-layer MiniLM
- Embedding dimension: 384
- Context length: 512 tokens
- Training: Trained on 1B+ sentence pairs

**Alternatives:**
- `all-mpnet-base-v2`: Higher quality, 768-dim
- `all-distilroberta-v1`: Faster, good balance
- Domain-specific models for technical resumes

### 3. Vector Store Layer

#### FAISS Implementation

```
Vector Index: IndexFlatIP (Inner Product)
    ↓
Normalized vectors (L2 norm = 1)
    ↓
Cosine Similarity = Inner Product
```

**Features:**
- Exact nearest neighbor search
- Highly optimized C++ implementation
- Memory-efficient storage
- Easy to scale to millions of vectors

**Advanced Options:**
- `IndexIVFFlat`: For 100K+ candidates
- `IndexHNSW`: Graph-based approximate search
- GPU acceleration: Available with `faiss-gpu`

#### ChromaDB Implementation

```
Collection → HNSW Index → Metadata Filtering → Results
```

**Features:**
- Built-in persistence
- Automatic collection management
- Metadata filtering
- Document storage alongside vectors

### 4. Retrieval Layer

#### Multi-Stage Retrieval Pipeline

**Stage 1: Broad Retrieval (Top-K = 50)**
```
Query Embedding
    ↓
Vector Similarity Search (FAISS/ChromaDB)
    ↓
Top 50 candidates (fast, ~50ms)
```

**Stage 2: Filter Application**
```
Retrieved Candidates
    ↓
Filter by: Skills, Experience, Location, etc.
    ↓
Filtered candidates
```

**Stage 3: Re-ranking (Top-K = 10)**
```
Query + Document pairs
    ↓
Cross-Encoder Model
    ↓
Precise relevance scores (accurate, ~300ms)
    ↓
Top 10 best matches
```

### 5. Re-ranking Layer

#### Cross-Encoder Architecture

```
[CLS] Query [SEP] Document [SEP]
    ↓
BERT-style Transformer
    ↓
Classification Head
    ↓
Relevance Score (0-1)
```

**Model: MS-MARCO MiniLM**
- Trained on Microsoft's MS-MARCO dataset
- 6-layer architecture
- Fine-tuned for passage ranking
- Higher accuracy than bi-encoders for ranking

**Score Combination:**
```python
final_score = 0.7 * rerank_score + 0.3 * retrieval_score
```

### 6. Query Processing Layer

#### Query Enhancement Pipeline

```
Raw Query
    ↓
Normalization (lowercase, whitespace)
    ↓
Expansion (synonyms, related terms)
    ↓
Keyword Extraction (stop word removal)
    ↓
Requirement Extraction (skills, experience, etc.)
```

**Synonym Expansion:**
- Technical term variations (JS → JavaScript)
- Role synonyms (ML → Machine Learning)
- Cloud platform expansions (AWS → Amazon Web Services)

**Requirement Extraction:**
- Skills: Pattern matching against tech stack
- Experience: Regex for "X years", "senior", "junior"
- Education: Degree level detection
- Location: Geographic entity recognition

### 7. RAG Layer

#### LLM Integration Architecture

```
Search Results + Query
    ↓
Prompt Engineering
    ↓
OpenAI GPT-4 API
    ↓
Structured Output (JSON/Text)
```

**Use Cases:**

1. **Match Explanations**
```
Prompt: "Explain why candidate X matches query Y"
Output: "This candidate is relevant because..."
```

2. **Candidate Summaries**
```
Prompt: "Summarize the top N candidates for role R"
Output: "The candidate pool shows strong expertise in..."
```

3. **Query Suggestions**
```
Prompt: "Suggest alternative queries for X"
Output: ["Query variant 1", "Query variant 2", ...]
```

**Cost Optimization:**
- Only enhance top K results (default: 5)
- Caching for repeated queries
- Async processing for batch operations

## Data Flow Diagrams

### Indexing Flow

```
┌─────────────┐
│Resume Files │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│Resume Processor │
└──────┬──────────┘
       │
       ▼
┌───────────────────┐
│CandidateResume    │
│Objects            │
└──────┬────────────┘
       │
       ▼
┌──────────────────┐
│Embedding         │
│Generator         │
└──────┬───────────┘
       │
       ▼
┌──────────────────┐
│Vector Store      │
│(FAISS/ChromaDB)  │
└──────────────────┘
```

### Search Flow

```
┌───────────┐
│User Query │
└─────┬─────┘
      │
      ▼
┌──────────────┐
│Query         │
│Processor     │
└─────┬────────┘
      │
      ▼
┌──────────────┐
│Embedding     │
│Generator     │
└─────┬────────┘
      │
      ▼
┌──────────────┐
│Vector Store  │
│Search        │
└─────┬────────┘
      │
      ▼
┌──────────────┐
│Filter Engine │
└─────┬────────┘
      │
      ▼
┌──────────────┐
│Re-Ranker     │
└─────┬────────┘
      │
      ▼
┌──────────────┐
│RAG Enhancer  │
│(Optional)    │
└─────┬────────┘
      │
      ▼
┌──────────────┐
│Search        │
│Results       │
└──────────────┘
```

## Performance Characteristics

### Latency Breakdown (1K candidates)

| Stage | Time | Notes |
|-------|------|-------|
| Query Processing | ~1ms | CPU-bound |
| Embedding Generation | ~5ms | GPU: <1ms |
| Vector Search | ~2ms | FAISS optimized |
| Filtering | ~1ms | In-memory |
| Re-ranking | ~200ms | 50 candidates |
| RAG Enhancement | ~2s | API latency |

### Scalability

| # Candidates | Index Size | Search Time | Memory |
|--------------|------------|-------------|--------|
| 1K | 1.5 MB | 2ms | 100 MB |
| 10K | 15 MB | 5ms | 200 MB |
| 100K | 150 MB | 20ms | 500 MB |
| 1M | 1.5 GB | 50ms | 2 GB |

**Optimization Strategies:**

1. **For 100K+ candidates**: Use FAISS IVF index
2. **For 1M+ candidates**: Use FAISS IVF + PQ (Product Quantization)
3. **For 10M+ candidates**: Distributed search (Milvus, Vespa)

## Security Considerations

### Data Privacy
- Resume data stored in-memory or local files
- No data sent to external services (except OpenAI for RAG)
- Embeddings are non-reversible (cannot reconstruct original text)

### API Security
- Rate limiting recommended for production
- Authentication/authorization layer needed
- Input validation and sanitization
- CORS configuration for web access

### Compliance
- GDPR: Right to deletion (remove from index)
- CCPA: Data access and deletion
- Audit logging for search queries

## Monitoring and Observability

### Key Metrics

1. **Search Performance**
   - Query latency (p50, p95, p99)
   - Throughput (queries/second)
   - Error rate

2. **Model Performance**
   - Embedding generation time
   - Re-ranking accuracy
   - RAG API latency

3. **System Health**
   - Memory usage
   - CPU utilization
   - Index size

### Logging

- Query logs: Track search patterns
- Error logs: Debug issues
- Performance logs: Identify bottlenecks

## Future Enhancements

### Near Term
1. **Hybrid Search**: Combine semantic + keyword (BM25)
2. **Diversity**: MMR algorithm for result diversity
3. **Feedback Loop**: Learn from user interactions
4. **Caching**: Query result cache

### Medium Term
1. **Fine-tuned Models**: Domain-specific embeddings
2. **Multi-modal**: Process images (photos, logos)
3. **Real-time Updates**: Incremental indexing
4. **Advanced Filters**: Boolean queries, ranges

### Long Term
1. **Neural Rewriting**: Query reformulation with LLMs
2. **Personalization**: User-specific ranking
3. **Active Learning**: Improve with labeled data
4. **Federated Search**: Search across multiple indices

## References

- [Sentence Transformers Documentation](https://www.sbert.net/)
- [FAISS: The Missing Manual](https://github.com/facebookresearch/faiss/wiki)
- [MS-MARCO Ranking](https://microsoft.github.io/msmarco/)
- [RAG: Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401)

