"""Generate semantic/structure-aware chunks from processed JSONL records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from src.chunking.semantic_structure_chunker import (
    SemanticStructureChunker,
    SemanticStructureConfig,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Input records not found: {path}")

    records = []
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
                    f"Expected a JSON object on line {line_number}: {path}"
                )
            records.append(record)
    return records


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate semantic/structure-aware chunks."
    )
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "data" / "processed" / "records.jsonl"),
    )
    parser.add_argument(
        "--output",
        default=str(
            PROJECT_ROOT / "data" / "processed"
            / "semantic_structure_chunks.jsonl"
        ),
    )
    parser.add_argument("--target-words", type=int, default=180)
    parser.add_argument("--min-words", type=int, default=60)
    parser.add_argument("--max-words", type=int, default=260)
    parser.add_argument("--similarity-threshold", type=float, default=0.55)
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    records = read_jsonl(input_path)
    config = SemanticStructureConfig(
        target_words=args.target_words,
        min_words=args.min_words,
        max_words=args.max_words,
        similarity_threshold=args.similarity_threshold,
        embedding_model=args.model,
    )
    chunker = SemanticStructureChunker(config)
    chunks = chunker.chunk_records(records)
    write_jsonl(chunks, output_path)

    word_counts = [chunk["word_count"] for chunk in chunks]
    document_count = len({
        chunk.get("document_id") for chunk in chunks
    })

    print("Semantic/structure-aware chunking completed.")
    print(f"Input:     {input_path}")
    print(f"Output:    {output_path}")
    print(f"Records:   {len(records)}")
    print(f"Documents: {document_count}")
    print(f"Chunks:    {len(chunks)}")
    if word_counts:
        print(f"Smallest chunk: {min(word_counts)} words")
        print(f"Largest chunk:  {max(word_counts)} words")
        print(f"Average chunk:  {mean(word_counts):.1f} words")


if __name__ == "__main__":
    main()
