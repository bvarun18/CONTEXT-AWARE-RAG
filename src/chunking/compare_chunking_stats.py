
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

FILES = {
    "Fixed-size": ROOT / "data" / "processed" / "fixed_size_chunks.jsonl",
    "Dynamic": ROOT / "data" / "processed" / "chunks.jsonl",
}


def load_chunks(path):
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    for method, path in FILES.items():
        if not path.exists():
            print(f"{method}: file not found: {path}")
            continue

        chunks = load_chunks(path)
        sizes = [chunk.get("word_count", len(chunk.get("text", "").split()))
                 for chunk in chunks]

        print(f"\n{method}")
        print("-" * 40)
        print(f"Chunks: {len(chunks)}")

        if sizes:
            print(f"Minimum words: {min(sizes)}")
            print(f"Maximum words: {max(sizes)}")
            print(f"Average words: {sum(sizes) / len(sizes):.1f}")
            print(f"Total chunk words: {sum(sizes)}")


if __name__ == "__main__":
    main()
