
from collections import defaultdict
from typing import Any


def fixed_size_chunk_records(
    records: list[dict[str, Any]],
    chunk_size: int = 180,
    overlap_words: int = 30,
) -> list[dict[str, Any]]:
    """
    Fixed-window baseline that combines records within each document.

    Records are ordered by their input order. Windows can cross section
    boundaries, but never cross document boundaries. Source and section
    metadata are retained for every generated chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap_words < 0:
        raise ValueError("overlap_words cannot be negative")

    if overlap_words >= chunk_size:
        raise ValueError("overlap_words must be smaller than chunk_size")

    documents: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for index, record in enumerate(records):
        text = str(record.get("text", "")).strip()
        if not text:
            continue

        # Use a stable document key where possible.
        document_key = str(
            record.get("document_id")
            or record.get("source_path")
            or record.get("file_name")
            or f"record-{index}"
        )
        documents[document_key].append(record)

    chunks: list[dict[str, Any]] = []
    step = chunk_size - overlap_words

    for document_key, document_records in documents.items():
        words: list[str] = []
        word_sources: list[dict[str, Any]] = []

        for record in document_records:
            record_words = str(record.get("text", "")).split()
            for word in record_words:
                words.append(word)
                word_sources.append(record)

        if not words:
            continue

        start = 0
        chunk_index = 0

        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            source_records = word_sources[start:end]

            # Keep unique section headings in the order they occur.
            section_headings = []
            seen_sections = set()

            for source in source_records:
                heading = source.get("section_heading")
                if heading and heading not in seen_sections:
                    section_headings.append(heading)
                    seen_sections.add(heading)

            first_source = source_records[0]
            last_source = source_records[-1]

            chunk_id = f"fixed::{document_key}::{chunk_index}"

            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": first_source.get("document_id"),
                    "file_name": first_source.get("file_name"),
                    "file_type": first_source.get("file_type"),
                    "source_path": first_source.get("source_path"),
                    "page_number": first_source.get("page_number"),
                    "page_numbers": list(
                        dict.fromkeys(
                            source.get("page_number")
                            for source in source_records
                            if source.get("page_number") is not None
                        )
                    ),
                    "section_heading": (
                        section_headings[0] if section_headings else None
                    ),
                    "section_headings": section_headings,
                    "text": " ".join(chunk_words),
                    "context_text": " ".join(chunk_words),
                    "word_count": len(chunk_words),
                    "chunk_index": chunk_index,
                    "parent_record_ids": list(
                        dict.fromkeys(
                            source["record_id"]
                            for source in source_records
                            if source.get("record_id") is not None
                        )
                    ),
                    "metadata": {
                        "chunking_method": "fixed_size",
                        "chunk_size_words": chunk_size,
                        "overlap_words": overlap_words,
                        "start_word": start,
                        "end_word": end,
                        "source_document_key": document_key,
                        "first_source_section": (
                            first_source.get("section_heading")
                        ),
                        "last_source_section": (
                            last_source.get("section_heading")
                        ),
                    },
                }
            )

            chunk_index += 1

            if end == len(words):
                break

            start += step

    return chunks
