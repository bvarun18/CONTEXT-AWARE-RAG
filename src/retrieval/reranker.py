
"""BM25-based reranking for dense-retrieval candidates."""

import re
from typing import Any

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Convert text to lowercase alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+", text.casefold())


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Rerank candidates using dense similarity, BM25, and query-term coverage.

    The weighted score avoids making query-term coverage the sole
    deciding factor. All original candidate metadata is preserved.
    """
    if not candidates:
        return []

    query_tokens = tokenize(query)
    if not query_tokens:
        return [
            {
                **candidate,
                "bm25_score": 0.0,
                "query_term_coverage": 0.0,
                "rerank_score": 0.0,
                "original_dense_rank": rank,
            }
            for rank, candidate in enumerate(candidates, start=1)
        ]

    documents = [
        tokenize(candidate.get("context_text") or candidate.get("text", ""))
        for candidate in candidates
    ]
    documents = [tokens or ["__empty_document__"] for tokens in documents]

    bm25 = BM25Okapi(documents)
    lexical_scores = bm25.get_scores(query_tokens)
    stopwords = {
    "what", "are", "the", "and", "for", "in",
    "a", "an", "of", "to", "is", "was", "were",
    "do", "does", "did", "how", "which", "that",
    "this",
   }

    unique_query_tokens = {
    token for token in query_tokens
    if token not in stopwords
   }

    scored = []

    for original_rank, (candidate, lexical_score, document_tokens) in enumerate(
        zip(candidates, lexical_scores, documents),
        start=1,
    ):
        coverage = (
            len(unique_query_tokens.intersection(document_tokens))
            / len(unique_query_tokens)
            if unique_query_tokens
            else 0.0
        )

        dense_score = float(candidate.get("faiss_score", 0.0))
        # Use candidate-pool BM25 scores uniformly so hybrid and dense-only
        # candidates are compared on the same scale before normalization.
        bm25_score = float(lexical_score)

        scored.append(
            {
                "candidate": candidate,
                "bm25_score": bm25_score,
                "query_term_coverage": coverage,
                "dense_score": dense_score,
                "original_dense_rank": original_rank,
            }
        )

    # Normalize scores within this candidate set so they are comparable.
    max_bm25 = max((max(0.0, item["bm25_score"]) for item in scored), default=0.0)
    min_dense = min(item["dense_score"] for item in scored)
    max_dense = max(item["dense_score"] for item in scored)
    dense_range = max_dense - min_dense

    for item in scored:
        normalized_bm25 = (
            max(0.0, item["bm25_score"]) / max_bm25 if max_bm25 > 0 else 0.0
        )
        normalized_dense = (
            (item["dense_score"] - min_dense) / dense_range
            if dense_range > 0
            else 1.0
        )

        # Dense relevance leads; lexical matching adds complementary evidence.
        item["rerank_score"] = (
           0.35 * normalized_dense
           + 0.55 * normalized_bm25
           + 0.10 * item["query_term_coverage"]
        )

        # Prefer candidates that contain at least one query term over
    # candidates with no lexical overlap at all.
    scored.sort(
        key=lambda item: (
            -int(item["query_term_coverage"] > 0),
            -item["rerank_score"],
            item["original_dense_rank"],
        )
    )

    return [
        {
            **item["candidate"],
            "bm25_score": item["bm25_score"],
            "query_term_coverage": item["query_term_coverage"],
            "rerank_score": item["rerank_score"],
            "original_dense_rank": item["original_dense_rank"],
        }
        for item in scored
    ]
