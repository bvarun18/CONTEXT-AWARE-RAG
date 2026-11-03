
"""Compare current ranking against BM25-first ranking."""

import json
from pathlib import Path

from src.evaluation import mean_reciprocal_rank, recall_at_k
from src.evaluation.run_evaluation import (
    K,
    RETRIEVAL_DEPTH,
    STRATEGIES,
    load_dataset,
    unique_in_order,
)
from src.ingestion.vector_index import search_faiss_index
from src.retrieval.reranker import rerank_candidates

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def bm25_first_rerank(query, candidates):
    """Rank by BM25 score first, then dense score, then original rank."""
    reranked = rerank_candidates(query, candidates)
    return sorted(
        reranked,
        key=lambda item: (
            -item["bm25_score"],
            -float(item.get("faiss_score", 0.0)),
            item["original_dense_rank"],
        ),
    )


def evaluate(label, config, dataset, use_bm25_first):
    rankings = []
    relevant_sets = []

    for question in dataset:
        candidates = search_faiss_index(
            query=question["question"],
            index_path=str(PROJECT_ROOT / config["index_path"]),
            metadata_path=str(PROJECT_ROOT / config["metadata_path"]),
            top_k=RETRIEVAL_DEPTH,
        )

        if use_bm25_first:
            chunks = bm25_first_rerank(question["question"], candidates)
        else:
            chunks = rerank_candidates(question["question"], candidates)

        document_ranking = unique_in_order(
            chunk.get("file_name", "Unknown source")
            for chunk in chunks[:RETRIEVAL_DEPTH]
        )
        rankings.append(document_ranking)
        relevant_sets.append(question["relevant_files"])

    answerable = [
        i for i, question in enumerate(dataset)
        if question["answerable"]
    ]

    recalls = [
        recall_at_k(rankings[i], relevant_sets[i], K)
        for i in answerable
    ]

    return {
        "strategy": label,
        "recall_at_3": sum(recalls) / len(recalls) if recalls else 0.0,
        "mrr": mean_reciprocal_rank(
            [rankings[i] for i in answerable],
            [relevant_sets[i] for i in answerable],
        ),
    }


def main():
    dataset = load_dataset()
    results = []

    for chunking, config in STRATEGIES.items():
        for bm25_first in (False, True):
            label = f"{chunking}_{'bm25_first' if bm25_first else 'current'}"
            print(f"Evaluating {label}...")
            results.append(
                evaluate(label, config, dataset, bm25_first)
            )

    for result in results:
        print(
            f"{result['strategy']}: "
            f"Recall@3={result['recall_at_3']:.3f}, "
            f"MRR={result['mrr']:.3f}"
        )

    output = (
        PROJECT_ROOT / "data" / "evaluation" / "results"
        / "bm25_first_experiment.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to: {output}")


if __name__ == "__main__":
    main()
