
"""Compare dynamic and fixed-size chunking retrieval performance."""

import csv
import json
import statistics
import time
from pathlib import Path

from src.evaluation import mean_reciprocal_rank, recall_at_k
from src.retrieval import retrieve

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "questions.json"
OUTPUT_DIR = PROJECT_ROOT / "data" / "evaluation" / "results"

# Request more chunks so the first three unique documents can be evaluated.
RETRIEVAL_DEPTH = 20
K = 3

STRATEGIES = {
    "dynamic": {
        "index_path": "data/processed/chunks_faiss.index",
        "metadata_path": "data/processed/chunks_faiss_metadata.json",
    },
    "fixed_size": {
        "index_path": "data/processed/fixed_size_faiss.index",
        "metadata_path": "data/processed/fixed_size_faiss_metadata.json",
    },
    "semantic_structure": {
        "index_path": "data/processed/semantic_structure_faiss.index",
        "metadata_path": "data/processed/semantic_structure_faiss_metadata.json",
    },
}


def unique_in_order(items):
    """Remove duplicates while preserving the original ranking."""
    return list(dict.fromkeys(items))


def load_dataset():
    """Load and validate evaluation questions."""
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Evaluation dataset must be a non-empty list.")

    required = {"id", "question", "relevant_files", "answerable"}

    for item in dataset:
        missing = required - item.keys()
        if missing:
            raise ValueError(
                f"Question {item.get('id', '<unknown>')} is missing: "
                f"{', '.join(sorted(missing))}"
            )

    return dataset


def evaluate_strategy(strategy_name, config, dataset):
    """Evaluate retrieval using document-level rankings."""
    details = []
    rankings = []
    relevant_sets = []
    answerable_recalls = []
    latencies = []

    for item in dataset:
        start = time.perf_counter()

        chunks = retrieve(
    item["question"],
    index_path=config["index_path"],
    metadata_path=config["metadata_path"],
    candidate_k=RETRIEVAL_DEPTH,
    final_k=RETRIEVAL_DEPTH,
    hybrid_search=True,
    use_cross_encoder=True,
    expand_context=True,
    context_neighbors=1,
)

        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

        # Collapse multiple chunks from one file into a single ranked document.
        chunk_files = [
            chunk.get("file_name", "Unknown source")
            for chunk in chunks
        ]
        document_ranking = unique_in_order(chunk_files)
        relevant_files = item["relevant_files"]

        recall = recall_at_k(document_ranking, relevant_files, K)
        rr = (
            1.0 / next(
                (
                    rank
                    for rank, name in enumerate(document_ranking, start=1)
                    if name in set(relevant_files)
                ),
                0,
            )
            if relevant_files and any(
                name in set(relevant_files) for name in document_ranking
            )
            else 0.0
        )

        rankings.append(document_ranking)
        relevant_sets.append(relevant_files)

        if item["answerable"]:
            answerable_recalls.append(recall)

        details.append({
            "strategy": strategy_name,
            "question_id": item["id"],
            "question": item["question"],
            "answerable": item["answerable"],
            "relevant_files": json.dumps(relevant_files),
            "retrieved_chunks": json.dumps(chunk_files),
            "unique_document_ranking": json.dumps(document_ranking),
            "recall_at_3": recall,
            "reciprocal_rank": rr,
            "latency_ms": round(elapsed_ms, 2),
        })

    answerable_rankings = [
        ranking for ranking, item in zip(rankings, dataset)
        if item["answerable"]
    ]
    answerable_relevant = [
        relevant for relevant, item in zip(relevant_sets, dataset)
        if item["answerable"]
    ]

    summary = {
        "strategy": strategy_name,
        "answerable_question_count": len(answerable_rankings),
        "recall_at_3": (
            sum(answerable_recalls) / len(answerable_recalls)
            if answerable_recalls else 0.0
        ),
        "mrr": mean_reciprocal_rank(
            answerable_rankings, answerable_relevant
        ),
        "mean_call_latency_ms": round(statistics.mean(latencies), 2),
        "median_call_latency_ms": round(statistics.median(latencies), 2),
        "timing_note": (
            "Elapsed time for retrieve() including any model/index loading "
            "and initialization performed by the retrieval stack. "
            "Not pure warm retrieval latency."
        ),
    }

    return summary, details


def main():
    dataset = load_dataset()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []
    all_details = []

    for strategy_name, config in STRATEGIES.items():
        print(f"Evaluating {strategy_name} chunking...")

        summary, details = evaluate_strategy(
            strategy_name, config, dataset
        )

        summaries.append(summary)
        all_details.extend(details)

    results = {
        "dataset": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
        "retrieval_depth": RETRIEVAL_DEPTH,
        "recall_cutoff": K,
        "ranking_unit": "unique source document",
        "summaries": summaries,
        "query_results": all_details,
    }

    json_path = OUTPUT_DIR / "retrieval_evaluation_depth20.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    csv_path = OUTPUT_DIR / "retrieval_evaluation_depth20.csv"
    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(all_details[0].keys())
        )
        writer.writeheader()
        writer.writerows(all_details)

    print("\n" + "=" * 64)
    print("DOCUMENT-LEVEL RETRIEVAL EVALUATION")
    print("=" * 64)

    for summary in summaries:
        print(f"\nStrategy: {summary['strategy']}")
        print(f"  Recall@{K}: {summary['recall_at_3']:.3f}")
        print(f"  MRR: {summary['mrr']:.3f}")
        print(
            "  Mean retrieve() call latency: "
            f"{summary['mean_call_latency_ms']:.2f} ms"
        )
        print(
            "  Median retrieve() call latency: "
            f"{summary['median_call_latency_ms']:.2f} ms"
        )

    print("\nTiming includes any initialization performed by retrieve().")
    print(f"Detailed JSON: {json_path}")
    print(f"Detailed CSV:  {csv_path}")


if __name__ == "__main__":
    main()
