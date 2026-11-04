
"""Hybrid FAISS and BM25 retrieval with reranking and context expansion."""

import json
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from src.retrieval.cross_encoder_reranker import (
    rerank_with_cross_encoder,
)

from src.ingestion.vector_index import MODEL_NAME, search_faiss_index
from src.retrieval.reranker import rerank_candidates

def _tokenize(text: str) -> list[str]:
    """Tokenize text and normalize common research-table terminology."""
    normalized = text.casefold()

    normalized = re.sub(
        r"\bfever\s+3\s*-\s*way\b",
        "fvr3",
        normalized,
    )
    normalized = re.sub(
        r"\bfever\s+2\s*-\s*way\b",
        "fvr2",
        normalized,
    )
    normalized = re.sub(
        r"\band\s+2\s*-\s*way\b",
        "and fvr2",
        normalized,
    )

    return re.findall(r"[a-z0-9]+", normalized)


def _load_all_chunks(metadata_path: str | Path) -> list[dict[str, Any]]:
    """Load chunk metadata in its stored index order."""
    path = Path(metadata_path)

    if not path.is_file():
        raise FileNotFoundError(f"Metadata not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        chunks = json.load(handle)

    if not isinstance(chunks, list):
        raise ValueError("FAISS metadata must contain a JSON list.")

    return [chunk for chunk in chunks if isinstance(chunk, dict)]




def _bm25_search(
    query: str,
    chunks: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    """Retrieve lexical candidates from the complete indexed collection."""
    if not chunks or top_k < 1:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    tokenized_chunks = [
        _tokenize(str(chunk.get("context_text") or chunk.get("text") or ""))
        for chunk in chunks
    ]

    # BM25Okapi requires non-empty token lists.
    tokenized_chunks = [
        tokens or ["__empty_document__"] for tokens in tokenized_chunks
    ]

    bm25 = BM25Okapi(tokenized_chunks)
    scores = bm25.get_scores(query_tokens)

    ranked_ids = sorted(
        range(len(chunks)),
        key=lambda index: (-float(scores[index]), index),
    )

    results: list[dict[str, Any]] = []

    for index in ranked_ids:
        score = float(scores[index])

        # Do not return chunks that have no lexical match.
        if score <= 0:
            break

        candidate = dict(chunks[index])
        candidate["bm25_retrieval_score"] = score
        candidate["retrieval_method"] = "bm25"
        results.append(candidate)

        if len(results) >= top_k:
            break

    return results


def _merge_candidates(
    dense_candidates: list[dict[str, Any]],
    lexical_candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge dense and lexical results without duplicate chunks."""
    merged: dict[str, dict[str, Any]] = {}

    for method, candidates in (
        ("dense", dense_candidates),
        ("bm25", lexical_candidates),
    ):
        for candidate in candidates:
            identity = (
                candidate.get("record_id")
                or candidate.get("chunk_id")
            )

            if not identity:
                identity = (
                    f"{candidate.get('document_id', '')}:"
                    f"{candidate.get('chunk_index', '')}:"
                    f"{candidate.get('text', '')}"
                )

            key = str(identity)

            if key not in merged:
                merged[key] = dict(candidate)
                merged[key]["retrieval_methods"] = [method]
            else:
                existing = merged[key]

                if method not in existing["retrieval_methods"]:
                    existing["retrieval_methods"].append(method)

                if "faiss_score" in candidate:
                    existing["faiss_score"] = candidate["faiss_score"]

                if "bm25_retrieval_score" in candidate:
                    existing["bm25_retrieval_score"] = (
                        candidate["bm25_retrieval_score"]
                    )

    return list(merged.values())


def _expand_context(
    selected: list[dict[str, Any]],
    all_chunks: list[dict[str, Any]],
    neighbors: int = 1,
) -> list[dict[str, Any]]:
    """Add nearby chunks from the same document and section."""
    if neighbors <= 0 or not selected:
        return selected

    positions: dict[tuple[str, int], dict[str, Any]] = {}

    for chunk in all_chunks:
        try:
            chunk_index = int(chunk["chunk_index"])
        except (KeyError, TypeError, ValueError):
            continue

        document_id = str(chunk.get("document_id") or "")
        positions[(document_id, chunk_index)] = chunk

    expanded: list[dict[str, Any]] = []
    seen: set[str] = set()

    for chunk in selected:
        document_id = str(chunk.get("document_id") or "")

        try:
            center_index = int(chunk["chunk_index"])
        except (KeyError, TypeError, ValueError):
            # Preserve candidates that lack positional metadata.
            key = str(chunk.get("record_id") or chunk.get("chunk_id") or "")
            if key and key not in seen:
                expanded.append(dict(chunk))
                seen.add(key)
            continue

        section = chunk.get("section_heading")

        for index in range(
            center_index - neighbors,
            center_index + neighbors + 1,
        ):
            candidate = positions.get((document_id, index))

            if candidate is None:
                continue

            if candidate.get("section_heading") != section:
                continue

            key = str(
                candidate.get("record_id")
                or candidate.get("chunk_id")
                or f"{document_id}:{index}"
            )

            if key not in seen:
                expanded.append(dict(candidate))
                seen.add(key)

    return expanded


def retrieve(
    query: str,
    index_path: str | Path = "data/processed/chunks_faiss.index",
    metadata_path: str | Path = "data/processed/chunks_faiss_metadata.json",
    candidate_k: int = 10,
    final_k: int = 3,
    model_name: str = MODEL_NAME,
    expand_context: bool = False,
    context_neighbors: int = 1,
    hybrid_search: bool = False,
    use_cross_encoder: bool = False,
) -> list[dict[str, Any]]:
    """Retrieve, rerank, and optionally expand evidence chunks."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must not be empty.")

    if candidate_k < 1:
        raise ValueError("candidate_k must be at least 1.")

    if final_k < 1:
        raise ValueError("final_k must be at least 1.")

    if context_neighbors < 0:
        raise ValueError("context_neighbors cannot be negative.")

    dense_candidates = search_faiss_index(
        query=query,
        index_path=index_path,
        metadata_path=metadata_path,
        top_k=candidate_k,
        model_name=model_name,
    )

    # Default mode preserves the original dense-retrieval behavior.
    if not hybrid_search:
        if not dense_candidates:
            return []

        reranked = rerank_candidates(query, dense_candidates)
        selected = reranked[:final_k]

        if not expand_context or not selected or context_neighbors == 0:
            return selected

        all_chunks = _load_all_chunks(metadata_path)

        return _expand_context(
            selected,
            all_chunks,
            neighbors=context_neighbors,
        )

    # Hybrid mode searches the complete collection with BM25,
    # even when dense retrieval returns no candidates.
    all_chunks = _load_all_chunks(metadata_path)

    lexical_candidates = _bm25_search(
        query=query,
        chunks=all_chunks,
        top_k=candidate_k,
    )

    candidates = _merge_candidates(
        dense_candidates,
        lexical_candidates,
    )

    if not candidates:
        return []

    if use_cross_encoder:
        reranked = rerank_with_cross_encoder(
            query=query,
            candidates=candidates,
        )
    else:
        reranked = rerank_candidates(
            query=query,
            candidates=candidates,
        )

    selected = reranked[:final_k]
    if not expand_context or not selected or context_neighbors == 0:
        return selected

    return _expand_context(
        selected,
        all_chunks,
        neighbors=context_neighbors,
    )
