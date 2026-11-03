# Module 3: Hybrid Retrieval and Context Selection

## 1. Objective

Module 3 retrieves relevant document chunks for a user query and ranks
them so that the most useful evidence can be passed to the answer-generation
module.

The implementation combines dense retrieval using FAISS with lexical
reranking using BM25 and query-term coverage.

## 2. Implementation

### 2.1 Dense retrieval

The system uses the Sentence Transformers model:

- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Vector index: FAISS `IndexFlatIP`
- Embeddings are normalized before indexing.
- Inner-product similarity between normalized vectors is used as cosine
  similarity.

The retriever searches the FAISS index and returns candidate chunks with
their metadata and dense similarity scores.

### 2.2 Candidate selection

The reusable retrieval function defaults to:

- Dense candidate pool: 10 chunks
- Final result count: 3 chunks

These values can be changed through the `candidate_k` and `final_k`
parameters.

### 2.3 BM25 reranking

The candidate chunks are reranked using:

1. Query-term coverage.
2. BM25 lexical relevance score.
3. Dense FAISS similarity as a tie-breaker.
4. Original dense rank as the final tie-breaker.

Query-term coverage is the proportion of unique query terms found in a
candidate's tokenized text.

The reranker uses `context_text` when available and falls back to `text`.
It preserves the candidate's original metadata and adds:

- `bm25_score`
- `query_term_coverage`
- `original_dense_rank`

### 2.4 Retrieval interface

Main implementation files:

- `src/retrieval/reranker.py`
- `src/retrieval/retriever.py`
- `src/retrieval/__init__.py`
- `src/ingestion/vector_index.py`

Example:

```python
from src.retrieval import retrieve

results = retrieve(
    "How does context expansion help retrieval?",
    candidate_k=10,
    final_k=3,
)

for result in results:
    print(result["text"])
    print(result.get("file_name"))
    print(result.get("section_heading"))
```

The function returns up to three ranked chunks, preserving available source
metadata and adding ranking fields.

## 3. Evaluation

The retrieval comparison uses 25 predefined questions and their associated
evidence phrases.

### 3.1 Results

| Metric | Dense top-3 baseline | BM25-reranked top-3 |
|---|---:|---:|
| Hit Rate@3 | 0.920 (23/25) | 1.000 (25/25) |
| MRR@3 | 0.853 | 0.907 |

Hit Rate@3 measures the fraction of questions with at least one relevant
result in the top three.

Mean Reciprocal Rank (MRR@3) averages the reciprocal rank of the first
relevant result within the top three; questions without a relevant result
within the top three contribute zero.

### 3.2 Observations

- Hit Rate@3 increased from 92% to 100% on this evaluation set.
- MRR@3 increased from 0.853 to 0.907.
- For Q19, the relevant evidence moved from dense rank 4 to reranked rank 1.
- For Q25, the relevant evidence moved from dense rank 7 to reranked rank 1.
- Some results moved down in rank, demonstrating that reranking can also
  change ordering unfavorably for individual queries.

### 3.3 Limitations

- The evaluation contains only 25 questions.
- Relevance is measured using predefined evidence-phrase matching.
- Results do not establish generalization to unseen queries.
- Query-term coverage is a lexical signal and may favor documents sharing
  query words without fully matching the user's intent.
- BM25 scores depend on the candidate pool and should not be interpreted
  as calibrated probabilities.
- Context expansion and answer faithfulness require separate evaluation.

## 4. Tests

The full test suite most recently reported 52 passing tests.

Relevant retrieval tests include:

- `tests/test_dynamic_reranking.py`
- `tests/test_dynamic_reranking_25.py`
- `tests/test_dynamic_retrieval_k_metrics.py`
- `tests/test_retriever.py`
- `tests/test_vector_index.py`

Run the full suite using:

```powershell
python -m pytest -q
```

Rerun the 25-question reranking experiment using:

```powershell
python -m tests.test_dynamic_reranking_25
```

## 5. Module 3 conclusion

The implemented pipeline retrieves dense candidates, reranks them using
lexical relevance and query-term coverage, and returns a configurable number
of evidence chunks with their metadata.

On the current 25-question test set, reranking improved Hit Rate@3 and MRR@3
relative to the dense top-three baseline. These results are preliminary and
should be reported with the evaluation-set size and phrase-matching method.

The retrieved chunks are intended to serve as evidence for Module 4,
Grounded Answer Generation.
