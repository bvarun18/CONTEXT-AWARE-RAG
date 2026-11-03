
"""Test whether a deeper candidate pool improves document retrieval."""

import json
from pathlib import Path

from src.evaluation import mean_reciprocal_rank, recall_at_k
from src.evaluation.run_evaluation import (
    K,
    STRATEGIES,
    load_dataset,
    unique_in_order,
)
from src.retrieval import retrieve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_K = 10
DEPTHS = (10, 20)


def evaluate(config, dataset, candidate_depth):
    rankings = []
    relevant_sets = []
    details = []

    for question in dataset:
        chunks = retrieve(
            question["question"],
            index_path=config["index_path"],
            metadata_path=config["metadata_path"],
            candidate_k=candidate_depth,
            final_k=FINAL_K,
        )

        ranking = unique_in_order(
            chunk.get("file_name", "Unknown source")
            for chunk in chunks
        )

        relevant = question["relevant_files"]
        rankings.append(ranking)
        relevant_sets.append(relevant)

        if question["id"] in ("Q09", "Q15"):
            details.append({
                "question_id": question["id"],
                "question": question["question"],
                "ranking": ranking,
                "relevant_files": relevant,
                "recall_at_3": recall_at_k(ranking, relevant, K),
            })

    answerable = [
        i for i, question in enumerate(dataset)
        if question["answerable"]
    ]

    recalls = [
        recall_at_k(rankings[i], relevant_sets[i], K)
        for i in answerable
    ]

    summary = {
        "candidate_depth": candidate_depth,
        "recall_at_3": sum(recalls) / len(recalls) if recalls else 0.0,
        "mrr": mean_reciprocal_rank(
            [rankings[i] for i in answerable],
            [relevant_sets[i] for i in answerable],
        ),
    }

    return summary, details


def main():
    dataset = load_dataset()
    results = []

    for strategy, config in STRATEGIES.items():
        for depth in DEPTHS:
            print(f"\nEvaluating {strategy}, candidate_k={depth}...")
            summary, details = evaluate(config, dataset, depth)
            summary["strategy"] = strategy
            results.append(summary)

            print(
                f"Recall@3={summary['recall_at_3']:.3f}, "
                f"MRR={summary['mrr']:.3f}"
            )

            for item in details:
                print(
                    f"  {item['question_id']} Recall@3="
                    f"{item['recall_at_3']:.3f}"
                )
                print(f"    Ranking: {item['ranking']}")

    output = (
        PROJECT_ROOT / "data" / "evaluation" / "results"
        / "candidate_depth_experiment.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to: {output}")


if __name__ == "__main__":
    main()
