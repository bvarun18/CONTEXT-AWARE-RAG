"""Hybrid FAISS and BM25 retrieval with reranking and context expansion."""

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.ingestion.vector_index import (
    MODEL_NAME,
    _get_embedding_model,
    search_faiss_index,
)
from src.retrieval.cross_encoder_reranker import (
    rerank_with_cross_encoder,
)
from src.retrieval.reranker import rerank_candidates


def _load_all_chunks(metadata_path: str | Path) -> list[dict[str, Any]]:
    """Load indexed chunk metadata in its stored document order."""
    path = Path(metadata_path)

    if not path.is_file():
        raise FileNotFoundError(f"Metadata not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        chunks = json.load(handle)

    if not isinstance(chunks, list):
        raise ValueError("FAISS metadata must contain a JSON list.")

    return [chunk for chunk in chunks if isinstance(chunk, dict)]

def _is_instruction_example(chunk: dict[str, Any]) -> bool:
    """Check whether a chunk is tagged as an instruction demonstration."""
    metadata = chunk.get("metadata") or {}
    source_metadata = metadata.get("source_metadata") or {}

    return source_metadata.get("is_instruction_example") is True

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
        _tokenize(
            str(chunk.get("context_text") or chunk.get("text") or "")
        )
        for chunk in chunks
    ]

    tokenized_chunks = [
        tokens or ["__empty_document__"]
        for tokens in tokenized_chunks
    ]

    bm25 = BM25Okapi(tokenized_chunks)
    scores = bm25.get_scores(query_tokens)

    ranked_ids = sorted(
        range(len(chunks)),
        key=lambda index: (-float(scores[index]), index),
    )

    results = []

    for index in ranked_ids:
        score = float(scores[index])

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
    merged = {}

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
    query: str,
    neighbors: int = 1,
    same_section_only: bool = True,
    similarity_threshold: float = 0.35,
    model_name: str = MODEL_NAME,
) -> list[dict[str, Any]]:
    """Add nearby chunks only when they are relevant to the query."""
    if neighbors <= 0 or not selected:
        return selected

    ordered = sorted(
        all_chunks,
        key=lambda chunk: (
            str(chunk.get("document_id", "")),
            int(chunk.get("chunk_index", -1)),
        ),
    )

    positions = {}
    for chunk in ordered:
        try:
            chunk_index = int(chunk["chunk_index"])
        except (KeyError, TypeError, ValueError):
            continue

        document_id = str(chunk.get("document_id") or "")
        positions[(document_id, chunk_index)] = chunk

    model = _get_embedding_model(model_name)
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]

    expanded = []
    seen = set()

    for chunk in selected:
        document_id = str(chunk.get("document_id") or "")

        try:
            center_index = int(chunk["chunk_index"])
        except (KeyError, TypeError, ValueError):
            center_index = -1

        key = (
            document_id,
            str(chunk.get("chunk_id") or chunk.get("record_id") or ""),
        )

        if key not in seen:
            expanded.append(dict(chunk))
            seen.add(key)

        if center_index < 0:
            continue

        section = chunk.get("section_heading")

        for index in range(
            center_index - neighbors,
            center_index + neighbors + 1,
        ):
            if index == center_index:
                continue

            candidate = positions.get((document_id, index))
            if candidate is None:
                continue

            if (
                same_section_only
                and candidate.get("section_heading") != section
            ):
                continue

            candidate_key = (
                document_id,
                str(
                    candidate.get("chunk_id")
                    or candidate.get("record_id")
                    or index
                ),
            )

            if candidate_key in seen:
                continue

            candidate_text = candidate.get("text") or ""
            if not candidate_text.strip():
                continue

            candidate_embedding = model.encode(
                [candidate_text],
                convert_to_numpy=True,
                normalize_embeddings=True,
            )[0]

            similarity = float(
                np.dot(query_embedding, candidate_embedding)
            )

            if similarity >= similarity_threshold:
                candidate_copy = dict(candidate)
                candidate_copy["context_similarity_score"] = similarity
                expanded.append(candidate_copy)
                seen.add(candidate_key)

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
    context_same_section_only: bool = True,
    context_similarity_threshold: float = 0.35,
    hybrid_search: bool = False,
    use_cross_encoder: bool = False,
) -> list[dict[str, Any]]:
    """
    Retrieve candidates using dense or hybrid search, rerank them,
    and optionally add relevant neighboring chunks.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must not be empty.")

    if (
        isinstance(candidate_k, bool)
        or not isinstance(candidate_k, int)
        or candidate_k < 1
    ):
        raise ValueError("candidate_k must be a positive integer.")

    if (
        isinstance(final_k, bool)
        or not isinstance(final_k, int)
        or final_k < 1
    ):
        raise ValueError("final_k must be a positive integer.")

    if (
        isinstance(context_neighbors, bool)
        or not isinstance(context_neighbors, int)
        or context_neighbors < 0
    ):
        raise ValueError("context_neighbors must be a non-negative integer.")

    if not isinstance(hybrid_search, bool):
        raise ValueError("hybrid_search must be a boolean.")

    if not isinstance(use_cross_encoder, bool):
        raise ValueError("use_cross_encoder must be a boolean.")

    if not isinstance(expand_context, bool):
        raise ValueError("expand_context must be a boolean.")

    if not isinstance(context_same_section_only, bool):
        raise ValueError("context_same_section_only must be a boolean.")

    if (
        isinstance(context_similarity_threshold, bool)
        or not isinstance(context_similarity_threshold, (int, float))
        or not math.isfinite(context_similarity_threshold)
        or not -1.0 <= context_similarity_threshold <= 1.0
    ):
        raise ValueError(
            "context_similarity_threshold must be between -1 and 1."
        )

    # Step 1: Dense FAISS retrieval
    dense_candidates = search_faiss_index(
        query=query,
        index_path=index_path,
        metadata_path=metadata_path,
        top_k=candidate_k,
        model_name=model_name,
    )

    # Step 2: Choose dense-only or hybrid retrieval
    if hybrid_search:
        all_chunks = _load_all_chunks(metadata_path)

        # Retrieve lexical candidates using BM25
        lexical_candidates = _bm25_search(
            query=query,
            chunks=all_chunks,
            top_k=candidate_k,
        )

        # Merge dense and lexical candidates
        candidates = _merge_candidates(
            dense_candidates,
            lexical_candidates,
        )

        if not candidates:
            return []

        # Step 3: Rerank hybrid candidates
        if use_cross_encoder:
            reranked = rerank_with_cross_encoder(
                query=query,
                candidates=candidates,
            )
        else:
            reranked = rerank_candidates(
                query,
                candidates,
            )

    else:
        # Preserve the original dense-only retrieval behavior
        if not dense_candidates:
            return []

        reranked = rerank_candidates(
            query,
            dense_candidates,
        )

        all_chunks = None

    # Step 4: Select top results
    selected = reranked[:final_k]

    if not selected:
        return []

    # Step 5: Optional embedding-filtered context expansion
    if not expand_context or context_neighbors == 0:
        return selected

    # Load metadata only when it has not already been loaded
    if all_chunks is None:
        all_chunks = _load_all_chunks(metadata_path)

    return _expand_context(
        selected,
        all_chunks,
        query=query,
        neighbors=context_neighbors,
        same_section_only=context_same_section_only,
        similarity_threshold=context_similarity_threshold,
        model_name=model_name,
    )



def retrieve_from_collection(
    query: str,
    documents: list[dict[str, Any]],
    upload_ids: list[str] | None = None,
    uploads_root: str | Path = "data/uploads",
    candidate_k: int = 30,
    final_k: int = 5,
    model_name: str = MODEL_NAME,
    expand_context: bool = False,
    context_neighbors: int = 1,
    context_same_section_only: bool = True,
    context_similarity_threshold: float = 0.35,
    hybrid_search: bool = True,
    use_cross_encoder: bool = True,
    exclude_instruction_examples: bool = False,
) -> list[dict[str, Any]]:
    """
    Retrieve and globally rerank evidence across uploaded documents.

    Exact duplicate chunks are removed across different uploads.
    Original metadata and upload IDs are preserved for citations.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must not be empty.")

    if not isinstance(documents, list):
        raise ValueError("documents must be a list.")

    if upload_ids is not None:
        if not isinstance(upload_ids, list):
            raise ValueError("upload_ids must be a list or None.")

        if any(
            not isinstance(upload_id, str) or not upload_id.strip()
            for upload_id in upload_ids
        ):
            raise ValueError(
                "Every upload_id must be a non-empty string."
            )

        if len(upload_ids) != len(set(upload_ids)):
            raise ValueError("upload_ids must not contain duplicates.")

        selected_upload_ids = set(upload_ids)

        documents = [
            document
            for document in documents
            if isinstance(document, dict)
            and document.get("upload_id") in selected_upload_ids
        ]

    if not isinstance(use_cross_encoder, bool):
        raise ValueError("use_cross_encoder must be a boolean.")

    if not isinstance(hybrid_search, bool):
        raise ValueError("hybrid_search must be a boolean.")

    if not documents:
        return []

    uploads_root = Path(uploads_root)

    collection_candidates = []
    collection_chunks = []

    seen_candidates = set()
    seen_content = set()

    # Step 1: Retrieve candidates from each uploaded document.
    for document in documents:

        if not isinstance(document, dict):
            raise ValueError(
                "Each document entry must be a dictionary."
            )

        upload_id = document.get("upload_id")

        if not isinstance(upload_id, str) or not upload_id.strip():
            raise ValueError(
                "Every document must have a valid upload_id."
            )

        document_index_dir = uploads_root / upload_id / "index"

        index_path = document_index_dir / "faiss.index"
        metadata_path = document_index_dir / "faiss_metadata.json"

        if not index_path.is_file():
            raise FileNotFoundError(
                f"FAISS index not found for upload: {upload_id}"
            )

        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"FAISS metadata not found for upload: {upload_id}"
            )

        # Load all chunks for collection-level context expansion.
        document_chunks = _load_all_chunks(metadata_path)

        for chunk in document_chunks:
            chunk_copy = dict(chunk)
            if exclude_instruction_examples and _is_instruction_example(chunk_copy):
                continue
            chunk_copy["document_id"] = upload_id
            chunk_copy["upload_id"] = upload_id
            collection_chunks.append(chunk_copy)

        # Retrieve candidates without expanding context yet.
        candidates = retrieve(
            query=query,
            index_path=index_path,
            metadata_path=metadata_path,
            candidate_k=candidate_k,
            final_k=candidate_k,
            model_name=model_name,
            expand_context=False,
            hybrid_search=hybrid_search,
            use_cross_encoder=False,
        )

        for candidate in candidates:
            candidate_copy = dict(candidate)
            if (
                exclude_instruction_examples
                and _is_instruction_example(candidate_copy)
            ):
                continue

            candidate_copy["document_id"] = upload_id
            candidate_copy["upload_id"] = upload_id

            # Normalize text for exact duplicate detection.
            normalized_text = " ".join(
                (candidate_copy.get("text") or "").casefold().split()
            )

            if not normalized_text:
                continue

            # Remove identical content across different uploads.
            content_identity = normalized_text

            if content_identity in seen_content:
                continue

            seen_content.add(content_identity)

            # Preserve a unique identity for each candidate.
            identity = (
                upload_id,
                str(
                    candidate_copy.get("chunk_id")
                    or candidate_copy.get("record_id")
                    or candidate_copy.get("chunk_index")
                    or normalized_text
                ),
            )

            if identity in seen_candidates:
                continue

            seen_candidates.add(identity)
            collection_candidates.append(candidate_copy)

    if not collection_candidates:
        return []

    # Step 2: Globally rerank candidates from all documents.
    if use_cross_encoder:
        reranked = rerank_with_cross_encoder(
            query=query,
            candidates=collection_candidates,
        )
    else:
        reranked = rerank_candidates(
            query,
            collection_candidates,
        )

    # Step 3: Select the best candidates across the collection.
    selected = reranked[:final_k]

    if not selected:
        return []

    # Step 4: Optionally expand context within each document.
    if not expand_context or context_neighbors == 0:
        return selected

    return _expand_context(
        selected,
        collection_chunks,
        query=query,
        neighbors=context_neighbors,
        same_section_only=context_same_section_only,
        similarity_threshold=context_similarity_threshold,
        model_name=model_name,
    )
