
import json
from pathlib import Path

from src.ingestion.vector_index import search_faiss_index


ROOT = Path(__file__).resolve().parents[1]

QUESTIONS_PATH = ROOT / "data/processed/evaluation_questions.json"
INDEX_PATH = ROOT / "data/processed/chunks_faiss.index"
METADATA_PATH = ROOT / "data/processed/chunks_faiss_metadata.json"


def main():
    with QUESTIONS_PATH.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    # These are the questions marked as misses in the previous run.
    missed_ids = {"Q11", "Q12", "Q14", "Q17", "Q19", "Q23", "Q25"}

    for question in questions:
        if question["id"] not in missed_ids:
            continue

        print("\n" + "=" * 80)
        print(f"{question['id']}: {question['query']}")
        print("Expected evidence phrases:")
        for phrase in question["evidence_phrases"]:
            print(f"  - {phrase}")

        results = search_faiss_index(
            query=question["query"],
            index_path=str(INDEX_PATH),
            metadata_path=str(METADATA_PATH),
            top_k=3,
        )

        for rank, result in enumerate(results, start=1):
            print(f"\n--- Rank {rank} ---")
            print(f"File: {result.get('file_name')}")
            print(f"Section: {result.get('section_heading')}")
            print(f"Score: {result.get('faiss_score', 0):.4f}")
            print("Text:")
            print(result.get("text", ""))


if __name__ == "__main__":
    main()
