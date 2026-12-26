
"""Process one uploaded document into an isolated searchable index."""

import json
from pathlib import Path
from typing import Any

from src.ingestion.record_builder import build_document_records
from src.ingestion.vector_index import build_faiss_index
from src.chunking.dynamic_chunker import DynamicChunker


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".html", ".htm", ".txt"}


def process_uploaded_document(
    file_path: str | Path,
    output_dir: str | Path,
    original_file_name: str | None = None,
) -> dict[str, Any]:
    """Extract, dynamically chunk, and index a single uploaded document."""
    source = Path(file_path).resolve()
    destination = Path(output_dir).resolve()

    if not source.is_file():
        raise FileNotFoundError(f"Uploaded document not found: {source}")

    if source.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            "Unsupported file type. Upload PDF, DOCX, HTML, or TXT."
        )

    destination.mkdir(parents=True, exist_ok=True)

    records = build_document_records(source)
    if not records:
        raise ValueError(
            "No text could be extracted from this document."
        )

    file_name = original_file_name or source.name
    for record in records:
        record["file_name"] = file_name

    # Use the unique upload directory name as the document ID.
    document_id = destination.parent.name

    for record in records:
        record["document_id"] = document_id

    # Apply the existing structure-aware dynamic chunker.
    chunks = DynamicChunker().chunk_records(records)
    if not chunks:
        raise ValueError(
            "No searchable text chunks were created from this document."
        )

    chunks_path = destination / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    index_path = destination / "faiss.index"
    metadata_path = destination / "faiss_metadata.json"

    indexed_count = build_faiss_index(
        records_path=chunks_path,
        index_path=index_path,
        metadata_path=metadata_path,
    )

    return {
        "document_id": records[0]["document_id"],
        "file_name": file_name,
        "file_type": records[0]["file_type"],
        "chunks_created": len(chunks),
        "chunks_indexed": indexed_count,
        "index_path": str(index_path),
        "metadata_path": str(metadata_path),
    }
