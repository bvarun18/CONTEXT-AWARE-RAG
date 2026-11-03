import json
from pathlib import Path
from typing import Any


DEFAULT_METADATA = Path("data/processed/faiss_metadata.json")
DEFAULT_OUTPUT = Path("data/processed/bm25_corpus.json")


def build_bm25_corpus(
    metadata_path: str | Path = DEFAULT_METADATA,
    output_path: str | Path = DEFAULT_OUTPUT,
) -> int:
    """
    Prepare a BM25-ready corpus using the IDs from FAISS metadata.

    The output preserves record IDs, text, and source metadata so
    lexical retrieval results can be mapped back to dense retrieval.
    """
    metadata_file = Path(metadata_path)
    output_file = Path(output_path)

    if not metadata_file.is_file():
        raise FileNotFoundError(
            f"FAISS metadata file not found: {metadata_file}"
        )

    with metadata_file.open("r", encoding="utf-8") as file:
        records: Any = json.load(file)

    if not isinstance(records, list):
        raise ValueError("FAISS metadata must contain a JSON list.")

    corpus: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for position, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(
                f"Metadata entry {position} must be a JSON object."
            )

        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(
                f"Metadata entry {position} has no valid record_id."
            )

        if record_id in seen_ids:
            raise ValueError(f"Duplicate record_id found: {record_id}")

        seen_ids.add(record_id)

        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            continue

        corpus.append(
            {
                "record_id": record_id,
                "text": text.strip(),
                "document_id": record.get("document_id"),
                "file_name": record.get("file_name"),
                "file_type": record.get("file_type"),
                "source_path": record.get("source_path"),
                "page_number": record.get("page_number"),
                "section_heading": record.get("section_heading"),
                "is_heading": record.get("is_heading", False),
                "metadata": record.get("metadata", {}),
            }
        )

    if not corpus:
        raise ValueError("No non-empty records are available for BM25.")

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(corpus, file, ensure_ascii=False, indent=2)

    print(f"BM25 corpus records: {len(corpus)}")
    print(f"BM25 corpus: {output_file.resolve()}")

    return len(corpus)


if __name__ == "__main__":
    build_bm25_corpus()
