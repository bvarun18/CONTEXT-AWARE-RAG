
"""Persistent registry for uploaded research papers."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REGISTRY_PATH = Path("data/uploads/registry.json")


def list_documents() -> list[dict[str, Any]]:
    """Return all successfully registered uploaded documents."""
    if not REGISTRY_PATH.is_file():
        return []

    with REGISTRY_PATH.open("r", encoding="utf-8") as file:
        documents = json.load(file)

    if not isinstance(documents, list):
        raise ValueError("Document registry must contain a JSON list.")

    return documents


def register_document(
    upload_id: str,
    document_info: dict[str, Any],
) -> dict[str, Any]:
    """Register a successfully processed uploaded document."""
    documents = list_documents()

    entry = {
        "upload_id": upload_id,
        "document_id": document_info["document_id"],
        "file_name": document_info["file_name"],
        "file_type": document_info["file_type"],
        "chunks_created": document_info["chunks_created"],
        "chunks_indexed": document_info["chunks_indexed"],
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    }

    # Replace an existing entry if the same upload ID is registered again.
    documents = [
        item for item in documents
        if item.get("upload_id") != upload_id
    ]
    documents.append(entry)

    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = REGISTRY_PATH.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(documents, file, ensure_ascii=False, indent=2)

    temporary_path.replace(REGISTRY_PATH)

    return entry
