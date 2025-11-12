# Search Algorithm Deep Dive

## Overview

The Mercor Candidate Search System uses a **multi-stage retrieval and re-ranking pipeline** to find the most relevant candidates efficiently and accurately.

## Algorithm Pipeline

### Stage 1: Query Processing (1-5ms)

```python
def process_query(raw_query: str) -> ProcessedQuery:
    """
    Input: "senior ML engineer with NLP experience"
    Output: ProcessedQuery with normalized text, keywords, and requirements
    """
    
    # Step 1: Normalization
    normalized = raw_query.lower().strip()
    normalized = re.sub(r'\s+', ' ', normalized)
    
    # Step 2: Keyword Extraction
    keywords = extract_keywords(normalized)
    # ["senior", "ml", "engineer", "nlp", "experience"]
    
    # Step 3: Synonym Expansion
    expanded = expand_with_synonyms(normalized)
    # "senior ml machine learning engineer with nlp natural language processing experience"
    
    # Step 4: Requirement Extraction
    requirements = {
        'skills': ['ml', 'nlp'],
        'experience_level': 'senior',
        'years_experience': None
    }
    
    return ProcessedQuery(
        normalized=normalized,
        expanded=expanded,
        keywords=keywords,
        requirements=requirements
    )
```

**Key Techniques:**
- Text normalization (lowercase, whitespace)
- Stop word removal
- Synonym expansion (ML → Machine Learning)
- Structured requirement extraction

---

### Stage 2: Embedding Generation (5-10ms)

```python
def generate_embedding(text: str) -> ndarray:
    """
    Convert text to 384-dimensional vector using sentence transformers.
    
    Architecture: 
    Input Text → Tokenization → BERT Layers → Mean Pooling → L2 Norm → Embedding
    """
    
    # Tokenization (WordPiece)
    tokens = tokenizer.encode(text, max_length=512)
    # ["senior", "ml", "engineer", "nlp"] → [101, 3026, 19875, 7145, ...]
    
    # Pass through 6-layer MiniLM transformer
    with torch.no_grad():
        outputs = model(tokens)
        # Shape: (1, seq_len, 384)
    
    # Mean pooling over sequence dimension
    embedding = outputs.mean(dim=1)
    # Shape: (1, 384)
    
    # L2 normalization for cosine similarity
    embedding = embedding / torch.norm(embedding)
    
    return embedding.numpy()
```

**Model Details:**
- **Architecture**: 6-layer MiniLM (distilled BERT)
- **Parameters**: 90M
- **Embedding dimension**: 384
- **Context length**: 512 tokens
- **Training**: Contrastive learning on 1B+ sentence pairs

**Why This Works:**
- Captures semantic meaning, not just keywords
- "ML engineer" and "machine learning engineer" → similar vectors
- Context-aware: "python" (programming) ≠ "python" (snake)

---

### Stage 3: Vector Similarity Search (2-50ms)

```python
def vector_search(query_embedding: ndarray, top_k: int = 50) -> List[Tuple[str, float]]:
    """
    Find top-K most similar candidates using FAISS.
    
    Similarity Metric: Cosine Similarity = Inner Product (for normalized vectors)
    """
    
    # FAISS IndexFlatIP (Inner Product)
    # For normalized vectors: cos(θ) = dot(a, b)
    
    scores, indices = faiss_index.search(
        query_embedding.reshape(1, -1), 
        k=top_k
    )
    
    # Returns:
    # indices: [45, 23, 89, 12, ...] (candidate indices)
    # scores: [0.89, 0.85, 0.83, 0.79, ...] (similarity scores)
    
    candidates = [
        (idx_to_candidate_id[idx], score)
        for idx, score in zip(indices[0], scores[0])
    ]
    
    return candidates
```

**FAISS Algorithm:**

1. **IndexFlatIP**: Exact nearest neighbor search
   - Computes dot product with all vectors
   - No approximation, 100% accurate
   - O(n·d) complexity where n=candidates, d=dimensions

2. **For Large Scale (100K+ candidates)**: Use IndexIVFFlat
   - Clusters vectors using k-means
   - Only searches relevant clusters
   - Trade accuracy for speed
   - 95%+ recall with 10x speedup

**Cosine Similarity Math:**

```
Given normalized vectors a and b:
cos(θ) = (a · b) / (||a|| × ||b||)
Since ||a|| = ||b|| = 1 (normalized):
cos(θ) = a · b (inner product)

Range: [-1, 1]
- 1.0: Identical direction (perfect match)
- 0.0: Orthogonal (no similarity)
- -1.0: Opposite direction (very dissimilar)
```

---

### Stage 4: Filtering (1-5ms)

```python
def apply_filters(candidates: List[Candidate], filters: dict) -> List[Candidate]:
    """
    Apply hard filters to candidates.
    All conditions must be satisfied (AND logic).
    """
    
    filtered = []
    
    for candidate in candidates:
        # Skill filtering
        if 'skills' in filters:
            required_skills = set(s.lower() for s in filters['skills'])
            candidate_skills = set(s.lower() for s in candidate.skills)
            if not required_skills.issubset(candidate_skills):
                continue  # Missing required skills
        
        # Experience level filtering
        if 'experience_level' in filters:
            if candidate.experience_level != filters['experience_level']:
                continue
        
        # Years of experience filtering
        if 'min_years_experience' in filters:
            if candidate.years_of_experience < filters['min_years_experience']:
                continue
        
        # Location filtering
        if 'location' in filters:
            if filters['location'].lower() not in candidate.location.lower():
                continue
        
        # Remote preference filtering
        if 'remote_preference' in filters:
            if candidate.remote_preference != filters['remote_preference']:
                continue
        
        # All filters passed
        filtered.append(candidate)
    
    return filtered
```

**Filter Types:**
- **Must-have** (hard constraints): Skills, certifications
- **Preferences** (soft constraints): Location, remote work
- **Range filters**: Years of experience, salary expectations

---

### Stage 5: Re-ranking with Cross-Encoder (200-500ms)

```python
def rerank_candidates(
    query: str, 
    candidates: List[Candidate],
    retrieval_scores: List[float],
    top_k: int = 10
) -> List[Tuple[Candidate, float]]:
    """
    Re-rank using cross-encoder for higher accuracy.
    
    Key Difference from Bi-Encoder:
    - Bi-encoder: encode query and documents separately, then compare
    - Cross-encoder: encode query+document together, more accurate but slower
    """
    
    # Prepare query-document pairs
    pairs = []
    for candidate in candidates:
        doc_text = candidate.to_searchable_text()
        pairs.append([query, doc_text])
    
    # Cross-encoder processes [CLS] query [SEP] document [SEP]
    # Attention mechanism can directly compare tokens
    rerank_scores = cross_encoder.predict(pairs)
    # Shape: (n_candidates,)
    
    # Combine retrieval and reranking scores
    # Give more weight to reranking (more accurate)
    alpha = 0.7  # reranking weight
    combined_scores = [
        alpha * rerank + (1 - alpha) * retrieval
        for rerank, retrieval in zip(rerank_scores, retrieval_scores)
    ]
    
    # Sort by combined score
    ranked = sorted(
        zip(candidates, combined_scores),
        key=lambda x: x[1],
        reverse=True
    )
    
    return ranked[:top_k]
```

**Why Re-ranking Works:**

1. **Bi-Encoder (Stage 3)**: Fast but approximate
   - Query and document encoded separately
   - Limited interaction between query and document
   - Good for broad recall

2. **Cross-Encoder (Stage 5)**: Slow but accurate
   - Query and document encoded together
   - Full attention between all tokens
   - Better for precision

**Performance Impact:**
- Typical improvement: +30-40% in relevance
- Cost: +200ms latency
- Worth it for final ranking quality

**Cross-Encoder Architecture:**
```
Input: [CLS] query [SEP] candidate_resume [SEP]
        ↓
    Tokenization
        ↓
    BERT Layers (6 layers)
    - Self-attention across query AND document
    - Query tokens can attend to document tokens directly
        ↓
    [CLS] Token Representation
        ↓
    Classification Head (Linear + Sigmoid)
        ↓
    Relevance Score [0, 1]
```

---

### Stage 6: RAG Enhancement (2-3s, optional)

```python
def enhance_with_rag(
    query: str,
    candidates: List[Candidate],
    scores: List[float]
) -> List[EnhancedResult]:
    """
    Use LLM to generate explanations for matches.
    """
    
    enhanced = []
    
    for candidate, score in zip(candidates[:5], scores[:5]):  # Only top 5
        # Create prompt
        prompt = f"""
        Query: "{query}"
        
        Candidate:
        - Name: {candidate.name}
        - Title: {candidate.title}
        - Skills: {', '.join(candidate.skills[:10])}
        - Experience: {candidate.years_of_experience} years
        
        Score: {score:.2f}
        
        Explain in 2-3 sentences why this candidate matches the query.
        """
        
        # Call OpenAI API
        response = openai.ChatCompletion.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": "You are an expert recruiter."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=200
        )
        
        explanation = response.choices[0].message.content
        
        enhanced.append(EnhancedResult(
            candidate=candidate,
            score=score,
            explanation=explanation
        ))
    
    return enhanced
```

**RAG Benefits:**
- Human-readable explanations
- Highlights key matching qualifications
- Helps recruiters make decisions faster
- Can suggest next steps or questions

**Cost Considerations:**
- Only enhance top 5-10 results
- Cache explanations for same query
- Use async for parallel processing
- Consider cheaper models for simple explanations

---

## Complete Algorithm Pseudocode

```python
def search(query_text: str, filters: dict, top_k: int) -> SearchResponse:
    """Complete search pipeline."""
    
    # Stage 1: Query Processing (1-5ms)
    processed_query = process_query(query_text)
    
    # Stage 2: Embedding (5-10ms)
    query_embedding = generate_embedding(processed_query.expanded)
    
    # Stage 3: Vector Search (2-50ms)
    # Retrieve more candidates than needed for re-ranking
    top_50_candidates, retrieval_scores = vector_search(
        query_embedding, 
        top_k=50
    )
    
    # Stage 4: Filtering (1-5ms)
    filtered_candidates = apply_filters(top_50_candidates, filters)
    
    # Stage 5: Re-ranking (200-500ms)
    top_10_candidates, rerank_scores = rerank_candidates(
        query=query_text,
        candidates=filtered_candidates,
        retrieval_scores=retrieval_scores,
        top_k=top_k
    )
    
    # Stage 6: RAG Enhancement (2-3s, optional)
    if use_rag:
        enhanced_results = enhance_with_rag(
            query=query_text,
            candidates=top_10_candidates,
            scores=rerank_scores
        )
    
    return SearchResponse(
        results=enhanced_results,
        total_time_ms=total_time,
        metadata={
            'retrieval_count': len(top_50_candidates),
            'filtered_count': len(filtered_candidates),
            'final_count': len(top_10_candidates)
        }
    )
```

---

## Algorithm Complexity Analysis

### Time Complexity

| Stage | Complexity | Notes |
|-------|------------|-------|
| Query Processing | O(m) | m = query length |
| Embedding | O(m²) | Transformer attention |
| Vector Search | O(n·d) | n = candidates, d = dimensions |
| Filtering | O(k) | k = retrieved candidates |
| Re-ranking | O(k·m·d) | Cross-encoder on k pairs |
| RAG | O(k·t) | t = LLM inference time |

**For Typical Case (n=10K, k=50, d=384, m=20):**
- Vector Search dominates at O(10K × 384) = ~4M operations
- With optimizations (FAISS), reduced to ~100K operations

### Space Complexity

| Component | Space | Notes |
|-----------|-------|-------|
| Embeddings | O(n·d) | 384 bytes per candidate |
| FAISS Index | O(n·d) | Same as embeddings |
| Models | O(1) | Loaded once, ~100MB |
| Query | O(m·d) | Temporary during search |

**For 10K Candidates:**
- Embeddings: 10K × 384 × 4 bytes ≈ 15 MB
- FAISS overhead: ~20 MB
- Models: ~100 MB
- **Total: ~150 MB**

---

## Optimization Strategies

### For Speed

1. **Approximate Search**: Use FAISS IVF
   ```python
   # Cluster vectors into 100 groups
   quantizer = faiss.IndexFlatIP(dimension)
   index = faiss.IndexIVFFlat(quantizer, dimension, 100)
   
   # Only search 10 nearest clusters
   index.nprobe = 10
   
   # 10x faster, 95%+ recall
   ```

2. **Reduce Re-ranking Scope**:
   ```python
   # Re-rank only top 20 instead of 50
   TOP_K_RETRIEVAL = 20  # instead of 50
   ```

3. **Batch Processing**:
   ```python
   # Process multiple queries at once
   embeddings = model.encode(queries, batch_size=32)
   ```

### For Accuracy

1. **Increase Retrieval Pool**:
   ```python
   TOP_K_RETRIEVAL = 100  # more candidates for re-ranking
   ```

2. **Better Models**:
   ```python
   # Larger, more accurate embedding model
   model = SentenceTransformer('all-mpnet-base-v2')  # 768-dim
   ```

3. **Hybrid Search**:
   ```python
   # Combine semantic + keyword search
   semantic_scores = vector_search(query_embedding)
   keyword_scores = bm25_search(query_keywords)
   combined = 0.7 * semantic + 0.3 * keyword
   ```

### For Scale

1. **Distributed Search**: Use Milvus or Vespa
2. **Caching**: Cache embeddings and common queries
3. **Incremental Indexing**: Update index without full rebuild
4. **GPU Acceleration**: Use CUDA for embedding generation

---

## Evaluation Metrics

### Relevance Metrics

1. **Precision@K**: What % of top-K are relevant?
   ```
   P@10 = (# relevant in top 10) / 10
   ```

2. **Recall@K**: What % of all relevant candidates are in top-K?
   ```
   R@10 = (# relevant in top 10) / (total # relevant)
   ```

3. **MRR (Mean Reciprocal Rank)**: How early is first relevant result?
   ```
   MRR = 1 / (rank of first relevant result)
   ```

4. **NDCG (Normalized Discounted Cumulative Gain)**: Quality of ranking
   ```
   NDCG@K = DCG@K / IDCG@K
   where DCG = Σ (relevance_i / log2(i + 1))
   ```

### Performance Metrics

1. **Latency**: Time to return results
2. **Throughput**: Queries per second
3. **Index Build Time**: Time to index N candidates
4. **Memory Usage**: RAM required for N candidates

---

## Conclusion

The Mercor search algorithm combines:
- **Speed**: Vector search for fast retrieval
- **Accuracy**: Cross-encoder for precise ranking
- **Intelligence**: RAG for explainability
- **Scalability**: FAISS for millions of candidates

This multi-stage approach is the **industry standard** for modern search systems, used by Google, Microsoft, and leading AI companies.

**Key Takeaway**: Trade off speed vs. accuracy at each stage to optimize for your use case.

