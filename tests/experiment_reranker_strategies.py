
"""Compare reranking strategies without modifying production code."""

import json
from pathlib import Path

from src.evaluation.run_evaluation import (
    K,
    RETRIEVAL_DEPTH,
    STRATEGIES,
    load_dataset,
    unique_in_order,
)
from src.evaluation import mean_reciprocal_rank, recall_at_k
from src.ingestion.vector_index import search_faiss_index
from src.retrieval.reranker import rerank_candidates

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "results"
    / "reranker_strategy_experiment.json"
)



def rrf_rerank(query, candidates, rrf_constant=60):
    """Fuse lexical and dense rankings using reciprocal rank fusion."""
    if not candidates:
        return []

    lexical_ranked = rerank_candidates(query, candidates)

    # The production reranker records each candidate's original dense rank.
    lexical_order = {
        item["original_dense_rank"]: rank
        for rank, item in enumerate(lexical_ranked, start=1)
    }

    scored = []
    for dense_rank, item in enumerate(candidates, start=1):
        lexical_rank = lexical_order[dense_rank]
        score = (
            1.0 / (rrf_constant + dense_rank)
            + 1.0 / (rrf_constant + lexical_rank)
        )
        scored.append((score, dense_rank, item))

    # Original dense rank breaks ties deterministically.
    scored.sort(key=lambda entry: (-entry[0], entry[1]))
    return [item for _, _, item in scored]



def evaluate_strategy(name, config, dataset):
    query_rankings = []
    relevant_sets = []

    for question in dataset:
        candidates = search_faiss_index(
            query=question["question"],
            index_path=str(PROJECT_ROOT / config["index_path"]),
            metadata_path=str(PROJECT_ROOT / config["metadata_path"]),
            top_k=RETRIEVAL_DEPTH,
        )

        if name.endswith("_rrf"):
            chunks = rrf_rerank(question["question"], candidates)
        else:
            chunks = rerank_candidates(question["question"], candidates)

        document_ranking = unique_in_order(
            chunk.get("file_name", "Unknown source")
            for chunk in chunks[:RETRIEVAL_DEPTH]
        )
        query_rankings.append(document_ranking)
        relevant_sets.append(question["relevant_files"])

    answerable = [
        i for i, question in enumerate(dataset)
        if question["answerable"]
    ]

    recalls = [
        recall_at_k(query_rankings[i], relevant_sets[i], K)
        for i in answerable
    ]
    mrr = mean_reciprocal_rank(
        [query_rankings[i] for i in answerable],
        [relevant_sets[i] for i in answerable],
    )

    return {
        "strategy": name,
        "answerable_question_count": len(answerable),
        "recall_at_3": sum(recalls) / len(recalls) if recalls else 0.0,
        "mrr": mrr,
    }


def main():
    dataset = load_dataset()
    results = []

    for chunking_name, config in STRATEGIES.items():
        for reranker_name in ("current", "rrf"):
            name = f"{chunking_name}_{reranker_name}"
            print(f"Evaluating {name}...")
            results.append(evaluate_strategy(name, config, dataset))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nResults")
    for result in results:
        print(
            f"{result['strategy']}: "
            f"Recall@3={result['recall_at_3']:.3f}, "
            f"MRR={result['mrr']:.3f}"
        )

    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
