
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

    hit_counts = {3: 0, 5: 0, 10: 0}
    reciprocal_ranks = []

    for question in questions:
        results = search_faiss_index(
            query=question["query"],
            index_path=str(INDEX_PATH),
            metadata_path=str(METADATA_PATH),
            top_k=10,
        )

        relevant_ranks = [
            rank
            for rank, result in enumerate(results, start=1)
            if is_relevant(result, question)
        ]

        first_rank = relevant_ranks[0] if relevant_ranks else None
        reciprocal_ranks.append(
            1.0 / first_rank if first_rank else 0.0
        )

        for k in hit_counts:
            if any(rank <= k for rank in relevant_ranks):
                hit_counts[k] += 1

        print(
            f"{question['id']} | first relevant rank="
            f"{first_rank if first_rank else 'not in top 10'}"
        )

    total = len(questions)
    print("\n=== DYNAMIC RETRIEVAL METRICS ===")
    for k, hits in hit_counts.items():
        print(
            f"Hit Rate@{k} = {hits / total:.3f} "
            f"({hits}/{total})"
        )

    print(
        f"MRR@10 = {sum(reciprocal_ranks) / total:.3f}"
    )


if __name__ == "__main__":
    main()
