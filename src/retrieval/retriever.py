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


def _est_tokens(text: str) -> float:
    """Consistent lightweight token estimate (matches evaluation scripts)."""
    return len(str(text or "").split()) * 1.33


def _dedupe_overlap_text(
    anchor_text: str,
    neighbor_text: str,
    *,
    is_after: bool,
    max_overlap_words: int = 60,
) -> str:
    """Remove duplicate boundary overlap words shared between adjacent chunks."""
    a_words = anchor_text.split()
    n_words = neighbor_text.split()
    if not a_words or not n_words:
        return neighbor_text.strip()
    limit = min(max_overlap_words, len(a_words), len(n_words))
    best = 0
    for size in range(limit, 2, -1):
        if is_after:
            left = [w.casefold() for w in a_words[-size:]]
            right = [w.casefold() for w in n_words[:size]]
        else:
            left = [w.casefold() for w in n_words[-size:]]
            right = [w.casefold() for w in a_words[:size]]
        if left == right:
            best = size
            break
    if best == 0:
        return neighbor_text.strip()
    remaining = n_words[best:] if is_after else n_words[:-best]
    return " ".join(remaining).strip()


def _truncate_to_token_budget(text: str, token_budget: int) -> str:
    """Trim neighbor text cleanly to stay within a token budget."""
    if token_budget < 25:
        return ""
    max_words = max(18, int(token_budget / 1.33))
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    snippet = " ".join(words[:max_words]).strip()
    # Prefer cutting at the last complete sentence boundary if it keeps >=50% of snippet.
    boundary = max(snippet.rfind(". "), snippet.rfind("? "), snippet.rfind("! "))
    if boundary >= len(snippet) * 0.5:
        return snippet[: boundary + 1].strip()
    return snippet


def _needs_context_expansion(anchor: dict[str, Any], query: str) -> bool:
    """Return True when an anchor or query is likely to benefit from neighbor context."""
    text = str(anchor.get("text") or "").strip()
    if not text:
        return False
    word_count = len(text.split())
    # Short or visibly truncated/continuation anchors often miss neighboring context.
    if word_count < 120:
        return True
    if not re.search(r'[.!?]["\')\]]*$', text):
        return True
    if text[0].islower():
        return True
    # Explanatory, methodological, comparative, multi-part, and list queries
    # frequently span paragraph boundaries.
    if re.search(
        r"\b(?:how|why|explain|describe|compare|comparison|difference|different|"
        r"similarities|step|steps|methodology|architecture|pipeline|workflow|"
        r"summarize|summary|list|both|combine|across|trade-?off|limitations?|"
        r"advantages?|disadvantages?|all|each|multiple)\b",
        query,
        re.I,
    ):
        return True
    if re.search(r"\band\s+(?:what|how|which|why|explain|describe)\b", query, re.I):
        return True
    return False


def _expand_context(
    selected: list[dict[str, Any]],
    all_chunks: list[dict[str, Any]],
    query: str,
    neighbors: int = 1,
    same_section_only: bool = True,
    similarity_threshold: float = 0.35,
    model_name: str = MODEL_NAME,
    expansion_mode: str = "attach",
    max_expansion_tokens: int = 220,
    selective_expansion: bool = True,
) -> list[dict[str, Any]]:
    """Expand retrieved chunks with relevant adjacent same-section neighbors.

    Modes:
      - "attach" (default): preserves exact ranked anchors, order, and list length.
        Attaches deduplicated adjacent text directly onto each anchor's `text`
        (storing `original_text` and rich expansion metadata) so downstream
        generation and citation verification see identical expanded evidence.
      - "interleave": legacy mode that inserts neighbor chunks as separate list
        entries right after their anchor (retained for ablation comparison).
      - "none": returns copies of `selected` unchanged.
    """
    if expansion_mode not in ("attach", "interleave", "none"):
        raise ValueError("expansion_mode must be 'attach', 'interleave', or 'none'.")
    if max_expansion_tokens < 0:
        raise ValueError("max_expansion_tokens must be non-negative.")

    if expansion_mode == "none" or neighbors <= 0 or not selected:
        return [dict(chunk) for chunk in selected]

    ordered = sorted(
        all_chunks,
        key=lambda chunk: (
            str(chunk.get("document_id", "")),
            int(chunk.get("chunk_index", -1)),
        ),
    )

    positions: dict[tuple[str, int], dict[str, Any]] = {}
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

    def _chunk_key(chunk: dict[str, Any], fallback_idx: int = -1) -> tuple[str, str]:
        doc_id = str(chunk.get("document_id") or "")
        cid = str(chunk.get("chunk_id") or chunk.get("record_id") or fallback_idx)
        return (doc_id, cid)

    if expansion_mode == "interleave":
        expanded: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for chunk in selected:
            document_id = str(chunk.get("document_id") or "")
            try:
                center_index = int(chunk["chunk_index"])
            except (KeyError, TypeError, ValueError):
                center_index = -1

            key = _chunk_key(chunk, center_index)
            if key not in seen:
                expanded.append(dict(chunk))
                seen.add(key)

            if center_index < 0:
                continue

            section = chunk.get("section_heading")
            for index in range(center_index - neighbors, center_index + neighbors + 1):
                if index == center_index:
                    continue
                candidate = positions.get((document_id, index))
                if candidate is None:
                    continue
                if same_section_only and candidate.get("section_heading") != section:
                    continue
                candidate_key = _chunk_key(candidate, index)
                if candidate_key in seen:
                    continue
                candidate_text = str(candidate.get("text") or "").strip()
                if not candidate_text:
                    continue
                candidate_embedding = model.encode(
                    [candidate_text],
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )[0]
                similarity = float(np.dot(query_embedding, candidate_embedding))
                if similarity >= similarity_threshold:
                    candidate_copy = dict(candidate)
                    candidate_copy["context_similarity_score"] = similarity
                    candidate_copy["expanded_context"] = True
                    candidate_copy["expansion_mode"] = "interleave"
                    candidate_copy["expansion_anchor_id"] = str(chunk.get("chunk_id") or "")
                    expanded.append(candidate_copy)
                    seen.add(candidate_key)
        return expanded

    # Default "attach" mode: keep exact ranked anchor list and slots intact.
    selected_keys = {_chunk_key(c, i) for i, c in enumerate(selected)}
    used_neighbor_keys: set[tuple[str, str]] = set()
    attached_results: list[dict[str, Any]] = []

    for chunk in selected:
        anchor = dict(chunk)
        anchor.setdefault("expanded_context", False)
        anchor.setdefault("expanded_neighbor_ids", [])
        anchor.setdefault("expanded_neighbor_pages", [])
        anchor.setdefault("expanded_tokens_added", 0.0)
        anchor["expansion_mode"] = "attach"

        if selective_expansion and not _needs_context_expansion(anchor, query):
            attached_results.append(anchor)
            continue

        if max_expansion_tokens <= 0:
            attached_results.append(anchor)
            continue

        document_id = str(anchor.get("document_id") or "")
        try:
            center_index = int(anchor["chunk_index"])
        except (KeyError, TypeError, ValueError):
            attached_results.append(anchor)
            continue

        anchor_text = str(anchor.get("text") or "").strip()
        if not anchor_text:
            attached_results.append(anchor)
            continue

        section = anchor.get("section_heading")
        before_parts: list[str] = []
        after_parts: list[str] = []
        neighbor_ids: list[str] = []
        neighbor_pages: list[Any] = []
        best_sim = 0.0
        remaining_budget = max_expansion_tokens

        # Prefer immediate neighbors first (distance 1, then 2, ...), after before?
        # Check both sides at each distance, ranking higher query similarity first.
        candidate_items: list[tuple[int, int, dict[str, Any], float, bool]] = []
        for index in range(center_index - neighbors, center_index + neighbors + 1):
            if index == center_index:
                continue
            candidate = positions.get((document_id, index))
            if candidate is None:
                continue
            if same_section_only and candidate.get("section_heading") != section:
                continue
            ckey = _chunk_key(candidate, index)
            if ckey in selected_keys or ckey in used_neighbor_keys:
                continue
            cand_text = str(candidate.get("text") or "").strip()
            if not cand_text:
                continue
            cand_emb = model.encode(
                [cand_text],
                convert_to_numpy=True,
                normalize_embeddings=True,
            )[0]
            sim = float(np.dot(query_embedding, cand_emb))
            if sim >= similarity_threshold:
                candidate_items.append((abs(index - center_index), index, candidate, sim, index > center_index))

        candidate_items.sort(key=lambda item: (item[0], -item[3], item[1]))

        tokens_added = 0.0
        for _, index, candidate, sim, is_after in candidate_items:
            if remaining_budget < 25:
                break
            ckey = _chunk_key(candidate, index)
            if ckey in used_neighbor_keys:
                continue
            deduped = _dedupe_overlap_text(
                anchor_text,
                str(candidate.get("text") or ""),
                is_after=is_after,
            )
            if not deduped or deduped.casefold() in anchor_text.casefold():
                continue
            trimmed = _truncate_to_token_budget(deduped, int(remaining_budget))
            if not trimmed:
                continue
            added = _est_tokens(trimmed)
            if is_after:
                after_parts.append(trimmed)
            else:
                before_parts.insert(0, trimmed)
            used_neighbor_keys.add(ckey)
            neighbor_ids.append(str(candidate.get("chunk_id") or index))
            cand_pages = candidate.get("page_numbers") or (
                [candidate["page_number"]] if candidate.get("page_number") is not None else []
            )
            for pg in cand_pages:
                if pg is not None and pg not in neighbor_pages:
                    neighbor_pages.append(pg)
            best_sim = max(best_sim, sim)
            tokens_added += added
            remaining_budget -= added

        if neighbor_ids:
            anchor["original_text"] = anchor_text
            combined_parts = before_parts + [anchor_text] + after_parts
            combined_text = "\n\n".join(p for p in combined_parts if p).strip()
            anchor["text"] = combined_text
            anchor["word_count"] = len(combined_text.split())
            orig_pages = list(anchor.get("page_numbers") or (
                [anchor["page_number"]] if anchor.get("page_number") is not None else []
            ))
            merged_pages = list(dict.fromkeys([p for p in orig_pages + neighbor_pages if p is not None]))
            anchor["page_numbers"] = merged_pages
            # Keep original anchor page_number intact when exact; only fill if missing.
            if anchor.get("page_number") is None and len(merged_pages) == 1:
                anchor["page_number"] = merged_pages[0]
            anchor["expanded_context"] = True
            anchor["expanded_neighbor_ids"] = neighbor_ids
            anchor["expanded_neighbor_pages"] = neighbor_pages
            anchor["expanded_tokens_added"] = round(tokens_added, 1)
            anchor["context_similarity_score"] = round(best_sim, 4)

        attached_results.append(anchor)

    return attached_results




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
    expansion_mode: str = "attach",
    max_expansion_tokens: int = 220,
    selective_expansion: bool = True,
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
        expansion_mode=expansion_mode,
        max_expansion_tokens=max_expansion_tokens,
        selective_expansion=selective_expansion,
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
    expansion_mode: str = "attach",
    max_expansion_tokens: int = 220,
    selective_expansion: bool = True,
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
        expansion_mode=expansion_mode,
        max_expansion_tokens=max_expansion_tokens,
        selective_expansion=selective_expansion,
    )
