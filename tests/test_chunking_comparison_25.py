
import json
from pathlib import Path

from src.ingestion.vector_index import search_faiss_index


ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = ROOT / "data/processed/evaluation_questions.json"

INDEXES = {
    "Fixed-size": {
        "index": ROOT / "data/processed/fixed_size_faiss.index",
        "metadata": ROOT / "data/processed/fixed_size_faiss_metadata.json",
    },
    "Dynamic": {
        "index": ROOT / "data/processed/chunks_faiss.index",
        "metadata": ROOT / "data/processed/chunks_faiss_metadata.json",
    },
}



import re


def normalize_text(text):
    """Normalize case and whitespace before phrase matching."""
    return re.sub(r"\s+", " ", text).strip().casefold()


def is_relevant(result, question):
    text = normalize_text(result.get("text", ""))

    return any(
        normalize_text(phrase) in text
        for phrase in question["evidence_phrases"]
    )



def evaluate(method, paths, questions):
    hits = 0
    reciprocal_ranks = []

    for question in questions:
        results = search_faiss_index(
            query=question["query"],
            index_path=str(paths["index"]),
            metadata_path=str(paths["metadata"]),
            top_k=3,
        )

        rank = next(
            (
                i
                for i, result in enumerate(results, start=1)
                if is_relevant(result, question)
            ),
            None,
        )

        if rank is None:
            reciprocal_ranks.append(0.0)
        else:
            hits += 1
            reciprocal_ranks.append(1.0 / rank)

        print(
            f"{question['id']} | {method} | "
            f"relevant_rank={rank or 'not in top 3'}"
        )

    total = len(questions)
    return {
        "hits": hits,
        "total": total,
        "hit_rate_at_3": hits / total if total else 0.0,
        "mrr_at_3": sum(reciprocal_ranks) / total if total else 0.0,
    }


def main():
    with QUESTIONS_PATH.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    if not questions:
        raise ValueError("Evaluation question set is empty")

    for paths in INDEXES.values():
        for path in paths.values():
            if not path.exists():
                raise FileNotFoundError(f"Required index file not found: {path}")

    print(f"Evaluation questions: {len(questions)}")
    summaries = {}

    for method, paths in INDEXES.items():
        print(f"\n{'=' * 60}\n{method}\n{'=' * 60}")
        summaries[method] = evaluate(method, paths, questions)

    print(f"\n{'=' * 60}\nFINAL RESULTS\n{'=' * 60}")

    for method, result in summaries.items():
        print(
            f"{method}: "
            f"Hit Rate@3={result['hit_rate_at_3']:.3f} "
            f"({result['hits']}/{result['total']}), "
            f"MRR@3={result['mrr_at_3']:.3f}"
        )


if __name__ == "__main__":
    main()
