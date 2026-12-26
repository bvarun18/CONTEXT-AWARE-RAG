
"""Build and search FAISS indexes using reusable embedding models."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_jsonl_records(
    records_path: str | Path,
) -> list[dict[str, Any]]:
    """Load valid, non-empty document records from JSONL."""
    path = Path(records_path)

    if not path.is_file():
        raise FileNotFoundError(f"Records file not found: {path}")

    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {path}"
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object on line {line_number}"
                )

            text = record.get("text")
            if isinstance(text, str) and text.strip():
                records.append(record)

    return records


def _assign_record_ids(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Assign deterministic IDs based on source fields."""
    assigned: list[dict[str, Any]] = []
    occurrences: dict[str, int] = {}

    for record in records:
        item = dict(record)

        identity_fields = {
            "document_id": item.get("document_id"),
            "file_name": item.get("file_name"),
            "source_path": item.get("source_path"),
            "page_number": item.get("page_number"),
            "section_heading": item.get("section_heading"),
            "text": item.get("text", "").strip(),
        }

        canonical = json.dumps(
            identity_fields,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(
            canonical.encode("utf-8")
        ).hexdigest()[:16]

        occurrence = occurrences.get(digest, 0)
        occurrences[digest] = occurrence + 1

        item["record_id"] = f"rec_{digest}_{occurrence:03d}"
        assigned.append(item)

    return assigned


@lru_cache(maxsize=4)
def _get_embedding_model(model_name: str) -> SentenceTransformer:
    """Load each embedding model once per process, preferring local cache."""
    print(f"Loading embedding model: {model_name}")
    try:
        return SentenceTransformer(
            model_name, device="cpu", local_files_only=True
        )
    except Exception:
        return SentenceTransformer(model_name, device="cpu")


@lru_cache(maxsize=4)
def _load_index_and_metadata(
    index_path: str,
    metadata_path: str,
) -> tuple[Any, list[dict[str, Any]]]:
    """Load and cache a FAISS index and its metadata."""
    index_file = Path(index_path)
    metadata_file = Path(metadata_path)

    if not index_file.is_file():
        raise FileNotFoundError(f"FAISS index not found: {index_file}")

    if not metadata_file.is_file():
        raise FileNotFoundError(f"Metadata not found: {metadata_file}")

    index = faiss.read_index(str(index_file))

    with metadata_file.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("FAISS metadata must contain a JSON list.")

    if index.ntotal != len(records):
        raise ValueError("FAISS index and metadata counts do not match.")

    if any(not isinstance(record, dict) for record in records):
        raise ValueError("Every metadata entry must be a JSON object.")

    if any(not record.get("record_id") for record in records):
        raise ValueError(
            "Metadata is missing record_id values. Rebuild the FAISS index."
        )

    return index, records


def build_faiss_index(
    records_path: str | Path,
    index_path: str | Path,
    metadata_path: str | Path,
    model_name: str = MODEL_NAME,
) -> int:
    """Embed records, assign stable IDs, and save a FAISS index."""
    records = load_jsonl_records(records_path)

    if not records:
        raise ValueError("No non-empty document records were found.")

    records = _assign_record_ids(records)
    model = _get_embedding_model(model_name)

    texts = [
        record.get("context_text", record["text"]).strip()
        for record in records
    ]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2 or embeddings.shape[0] != len(records):
        raise ValueError("Embedding output has an unexpected shape.")

    if embeddings.shape[1] == 0:
        raise ValueError("Embedding dimension must be greater than zero.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid numeric values.")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    index_file = Path(index_path)
    metadata_file = Path(metadata_path)

    index_file.parent.mkdir(parents=True, exist_ok=True)
    metadata_file.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(index_file))

    with metadata_file.open("w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)

    # Avoid retaining stale cached copies if this index is rebuilt.
    _load_index_and_metadata.cache_clear()

    print(f"Indexed records: {len(records)}")
    print(f"Vector dimension: {dimension}")
    print(f"FAISS index: {index_file.resolve()}")
    print(f"Metadata: {metadata_file.resolve()}")

    return len(records)


def search_faiss_index(
    query: str,
    index_path: str | Path,
    metadata_path: str | Path,
    top_k: int = 3,
    model_name: str = MODEL_NAME,
) -> list[dict[str, Any]]:
    """Search FAISS and return ranked records with ID and score metadata."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must not be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    index_file = str(Path(index_path).resolve())
    metadata_file = str(Path(metadata_path).resolve())

    index, records = _load_index_and_metadata(
        index_file,
        metadata_file,
    )

    model = _get_embedding_model(model_name)

    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    query_vector = np.asarray(query_vector, dtype=np.float32)

    if query_vector.ndim != 2 or query_vector.shape[1] != index.d:
        raise ValueError(
            "Query embedding dimension does not match FAISS index."
        )

    if not np.isfinite(query_vector).all():
        raise ValueError("Query embedding contains invalid numeric values.")

    count = min(top_k, index.ntotal)
    scores, ids = index.search(query_vector, count)

    results: list[dict[str, Any]] = []

    for score, faiss_id in zip(scores[0], ids[0]):
        if faiss_id < 0:
            continue

        result = dict(records[int(faiss_id)])
        result["faiss_score"] = float(score)
        result["faiss_id"] = int(faiss_id)
        results.append(result)

    return results
