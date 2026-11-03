
import json
from pathlib import Path

from src.chunking.fixed_size_chunker import fixed_size_chunk_records


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "records.jsonl"
OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "fixed_size_chunks.jsonl"
)


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input records not found: {INPUT_PATH}")

    records = []

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    chunks = fixed_size_chunk_records(
        records,
        chunk_size=180,
        overlap_words=30,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    word_counts = [chunk["word_count"] for chunk in chunks]

    print("Fixed-size chunking complete")
    print(f"Input records: {len(records)}")
    print(f"Generated chunks: {len(chunks)}")
    print(f"Output: {OUTPUT_PATH}")

    if word_counts:
        print(f"Smallest chunk: {min(word_counts)} words")
        print(f"Largest chunk: {max(word_counts)} words")
        print(f"Average chunk size: {sum(word_counts) / len(word_counts):.1f} words")
    else:
        print("No chunks generated.")


if __name__ == "__main__":
    main()
