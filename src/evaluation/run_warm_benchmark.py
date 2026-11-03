
"""Benchmark warm retrieval latency for dynamic and fixed-size chunking."""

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

RETRIEVAL_DEPTH = 10
K = 3
WARMUP_ROUNDS = 1
MEASUREMENT_ROUNDS = 10

STRATEGIES = {
    "dynamic": {
        "index_path": "data/processed/chunks_faiss.index",
        "metadata_path": "data/processed/chunks_faiss_metadata.json",
    },
    "fixed_size": {
        "index_path": "data/processed/fixed_size_faiss.index",
        "metadata_path": "data/processed/fixed_size_faiss_metadata.json",
    },
}


def unique_in_order(items):
    """Remove duplicate filenames without changing ranking order."""
    return list(dict.fromkeys(items))


def load_dataset():
    """Load the evaluation questions."""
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


def run_strategy(strategy_name, config, dataset):
    """Measure repeated warm retrieval calls and calculate ranking metrics."""
    timings = []
    details = []
    rankings = []
    relevant_sets = []

    # Warm up each question once. Do not include warm-up calls in timings.
    print(f"  Warming up {strategy_name}...")
    for item in dataset:
        retrieve(
            item["question"],
            index_path=config["index_path"],
            metadata_path=config["metadata_path"],
            candidate_k=RETRIEVAL_DEPTH,
            final_k=RETRIEVAL_DEPTH,
        )

    # Repeat all questions to reduce the effect of one-off timing noise.
    print(f"  Measuring {MEASUREMENT_ROUNDS} rounds...")
    for item in dataset:
        query_times = []
        last_chunks = None

        for _ in range(MEASUREMENT_ROUNDS):
            start = time.perf_counter()
            chunks = retrieve(
                item["question"],
                index_path=config["index_path"],
                metadata_path=config["metadata_path"],
                candidate_k=RETRIEVAL_DEPTH,
                final_k=RETRIEVAL_DEPTH,
            )
            query_times.append((time.perf_counter() - start) * 1000)
            last_chunks = chunks

        timings.extend(query_times)

        chunk_files = [
            chunk.get("file_name", "Unknown source")
            for chunk in (last_chunks or [])
        ]
        ranking = unique_in_order(chunk_files)
        relevant = item["relevant_files"]

        rankings.append(ranking)
        relevant_sets.append(relevant)

        details.append({
            "strategy": strategy_name,
            "question_id": item["id"],
            "question": item["question"],
            "answerable": item["answerable"],
            "relevant_files": json.dumps(relevant),
            "unique_document_ranking": json.dumps(ranking),
            "recall_at_3": recall_at_k(ranking, relevant, K),
            "latency_median_ms": round(statistics.median(query_times), 3),
            "latency_mean_ms": round(statistics.mean(query_times), 3),
            "measurement_rounds": MEASUREMENT_ROUNDS,
        })

    # Keep retrieval-quality metrics consistent with the original evaluation:
    # evaluate answerable questions only.
    answerable_pairs = [
        (ranking, item["relevant_files"])
        for ranking, item in zip(rankings, dataset)
        if item["answerable"]
    ]

    answerable_rankings = [pair[0] for pair in answerable_pairs]
    answerable_relevant = [pair[1] for pair in answerable_pairs]

    recall_scores = [
        recall_at_k(ranking, relevant, K)
        for ranking, relevant in answerable_pairs
    ]

    summary = {
        "strategy": strategy_name,
        "answerable_question_count": len(answerable_pairs),
        "warmup_rounds_per_question": WARMUP_ROUNDS,
        "measurement_rounds_per_question": MEASUREMENT_ROUNDS,
        "recall_at_3": (
            sum(recall_scores) / len(recall_scores)
            if recall_scores else 0.0
        ),
        "mrr": mean_reciprocal_rank(
            answerable_rankings,
            answerable_relevant,
        ),
        "warm_latency_mean_ms": round(statistics.mean(timings), 3),
        "warm_latency_median_ms": round(statistics.median(timings), 3),
        "warm_latency_p95_ms": round(
            sorted(timings)[min(
                len(timings) - 1,
                int(0.95 * len(timings)),
            )],
            3,
        ),
        "timing_note": (
            "Warm retrieve() call timings after one untimed pass through "
            "each question. Includes query embedding and reranking; excludes "
            "the initial model/index load. Results are machine- and "
            "environment-dependent."
        ),
    }

    return summary, details


def main():
    dataset = load_dataset()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []
    all_details = []

    for strategy_name, config in STRATEGIES.items():
        print(f"Benchmarking {strategy_name} chunking...")
        summary, details = run_strategy(strategy_name, config, dataset)
        summaries.append(summary)
        all_details.extend(details)

    result = {
        "dataset": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
        "retrieval_depth": RETRIEVAL_DEPTH,
        "recall_cutoff": K,
        "ranking_unit": "unique source document",
        "summaries": summaries,
        "query_results": all_details,
    }

    json_path = OUTPUT_DIR / "warm_retrieval_benchmark.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    csv_path = OUTPUT_DIR / "warm_retrieval_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(all_details[0].keys()),
        )
        writer.writeheader()
        writer.writerows(all_details)

    print("\n" + "=" * 64)
    print("WARM RETRIEVAL BENCHMARK")
    print("=" * 64)

    for summary in summaries:
        print(f"\nStrategy: {summary['strategy']}")
        print(f"  Recall@{K}: {summary['recall_at_3']:.3f}")
        print(f"  MRR: {summary['mrr']:.3f}")
        print(
            "  Mean warm latency: "
            f"{summary['warm_latency_mean_ms']:.3f} ms"
        )
        print(
            "  Median warm latency: "
            f"{summary['warm_latency_median_ms']:.3f} ms"
        )
        print(
            "  Approximate p95 warm latency: "
            f"{summary['warm_latency_p95_ms']:.3f} ms"
        )

    print(f"\nJSON: {json_path}")
    print(f"CSV:  {csv_path}")


if __name__ == "__main__":
    main()
