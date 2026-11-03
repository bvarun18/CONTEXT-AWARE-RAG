
import json
import re
from pathlib import Path

from src.ingestion.vector_index import search_faiss_index

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = ROOT / "data/processed/evaluation_questions.json"
INDEX_PATH = ROOT / "data/processed/chunks_faiss.index"
METADATA_PATH = ROOT / "data/processed/chunks_faiss_metadata.json"


def normalize(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def is_relevant(result, question):
    text = normalize(result.get("text", ""))
    return any(
        normalize(phrase) in text
        for phrase in question["evidence_phrases"]
    )


def main():
    questions = json.loads(
        QUESTIONS_PATH.read_text(encoding="utf-8")
    )

    for question in questions:
        if question["id"] not in {"Q19", "Q25"}:
            continue

        results = search_faiss_index(
            query=question["query"],
            index_path=str(INDEX_PATH),
            metadata_path=str(METADATA_PATH),
            top_k=10,
        )

        print(f"\n{'=' * 70}")
        print(f'{question["id"]}: {question["query"]}')

        found = False
        for rank, result in enumerate(results, start=1):
            relevant = is_relevant(result, question)
            if relevant:
                found = True

            print(
                f"\nRank {rank} | "
                f"relevant={relevant} | "
                f"score={result['faiss_score']:.4f}"
            )
            print("File:", result.get("file_name"))
            print("Section:", result.get("section_heading"))
            print("Text:", result.get("text", ""))

        if not found:
            print("\nNo exact evidence phrase found in the top 10.")


if __name__ == "__main__":
    main()
