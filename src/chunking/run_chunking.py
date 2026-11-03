"""Command-line runner for the dynamic chunking module."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.chunking.dynamic_chunker import ChunkingConfig, DynamicChunker


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create context-aware chunks from processed JSONL records."
    )
    parser.add_argument(
        "--input",
        default="data/processed/records.jsonl",
        help="Input JSONL file.",
    )
    parser.add_argument(
        "--output",
        default="data/processed/chunks.jsonl",
        help="Output JSONL file.",
    )
    parser.add_argument("--target-words", type=int, default=180)
    parser.add_argument("--min-words", type=int, default=60)
    parser.add_argument("--max-words", type=int, default=260)
    parser.add_argument("--overlap-words", type=int, default=30)

    args = parser.parse_args()

    config = ChunkingConfig(
        target_words=args.target_words,
        min_words=args.min_words,
        max_words=args.max_words,
        overlap_words=args.overlap_words,
    )

    chunker = DynamicChunker(config)
    chunks = chunker.chunk_jsonl(
        Path(args.input),
        Path(args.output),
    )

    document_count = len({
        chunk["document_id"] for chunk in chunks
    })

    print("Dynamic chunking completed.")
    print(f"Input:     {args.input}")
    print(f"Output:    {args.output}")
    print(f"Documents: {document_count}")
    print(f"Chunks:    {len(chunks)}")

    if chunks:
        word_counts = [chunk["word_count"] for chunk in chunks]
        print(f"Smallest chunk: {min(word_counts)} words")
        print(f"Largest chunk:  {max(word_counts)} words")
        print(
            "Average chunk:  "
            f"{sum(word_counts) / len(word_counts):.1f} words"
        )


if __name__ == "__main__":
    main()