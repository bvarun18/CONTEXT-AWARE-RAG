"""Fair document-level evaluation of three chunking strategies.

This script preserves the existing retrieval implementation and indexes.
It compares the initial reranked results with the same results after context
expansion, then checks whether expansion changes the unique-document ranking.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

from src.evaluation import recall_at_k
from src.retrieval import retrieve

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "questions.json"
OUTPUT_DIR = PROJECT_ROOT / "data" / "evaluation" / "results"

# Keep these settings identical for all three strategies.
RETRIEVAL_DEPTH = 20
K = 3
CONTEXT_NEIGHBORS = 1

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


def unique_in_order(items: list[str]) -> list[str]:
    """Remove duplicates without changing their first-occurrence order."""
    return list(dict.fromkeys(items))


def document_names(chunks: list[dict[str, Any]]) -> list[str]:
    return [str(chunk.get("file_name") or "Unknown source") for chunk in chunks]


def reciprocal_rank(ranking: list[str], relevant_files: list[str]) -> float:
    """Return reciprocal rank of the first relevant document, or zero."""
    relevant = set(relevant_files)
    for rank, name in enumerate(ranking, start=1):
        if name in relevant:
            return 1.0 / rank
    return 0.0


def load_dataset() -> list[dict[str, Any]]:
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Evaluation dataset must be a non-empty JSON list.")

    required = {"id", "question", "relevant_files", "answerable"}
    for item in dataset:
        missing = required - item.keys()
        if missing:
            raise ValueError(
                f"Question {item.get('id', '<unknown>')} is missing: "
                f"{', '.join(sorted(missing))}"
            )
        if not isinstance(item["relevant_files"], list):
            raise ValueError(f"Question {item['id']} relevant_files must be a list.")

    return dataset


def run_retrieval(
    question: str,
    config: dict[str, str],
    expand_context: bool,
) -> tuple[list[dict[str, Any]], float]:
    start = time.perf_counter()
    chunks = retrieve(
        question,
        index_path=str(PROJECT_ROOT / config["index_path"]),
        metadata_path=str(PROJECT_ROOT / config["metadata_path"]),
        candidate_k=RETRIEVAL_DEPTH,
        final_k=RETRIEVAL_DEPTH,
        hybrid_search=True,
        use_cross_encoder=True,
        expand_context=expand_context,
        context_neighbors=CONTEXT_NEIGHBORS,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000
    return chunks, elapsed_ms


def evaluate_strategy(
    strategy_name: str,
    config: dict[str, str],
    dataset: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    details: list[dict[str, Any]] = []
    initial_recalls: list[float] = []
    expanded_recalls: list[float] = []
    initial_rrs: list[float] = []
    expanded_rrs: list[float] = []
    initial_latencies: list[float] = []
    expanded_pipeline_latencies: list[float] = []
    ranking_mismatches = 0

    for item in dataset:
        question = item["question"]
        relevant_files = item["relevant_files"]

        # The two calls use the same retrieval settings; only expansion differs.
        initial_chunks, initial_ms = run_retrieval(question, config, False)
        expanded_chunks, expanded_ms = run_retrieval(question, config, True)

        initial_chunk_files = document_names(initial_chunks)
        expanded_chunk_files = document_names(expanded_chunks)
        initial_ranking = unique_in_order(initial_chunk_files)
        expanded_ranking = unique_in_order(expanded_chunk_files)

        ranking_unchanged = initial_ranking == expanded_ranking
        if not ranking_unchanged:
            ranking_mismatches += 1

        initial_recall = recall_at_k(initial_ranking, relevant_files, K)
        expanded_recall = recall_at_k(expanded_ranking, relevant_files, K)
        initial_mrr = reciprocal_rank(initial_ranking, relevant_files)
        expanded_mrr = reciprocal_rank(expanded_ranking, relevant_files)

        if item["answerable"]:
            initial_recalls.append(initial_recall)
            expanded_recalls.append(expanded_recall)
            initial_rrs.append(initial_mrr)
            expanded_rrs.append(expanded_mrr)

        initial_latencies.append(initial_ms)
        expanded_pipeline_latencies.append(expanded_ms)

        initial_ids = [
            str(chunk.get("chunk_id") or chunk.get("record_id") or "")
            for chunk in initial_chunks
        ]
        expanded_ids = [
            str(chunk.get("chunk_id") or chunk.get("record_id") or "")
            for chunk in expanded_chunks
        ]

        details.append({
            "strategy": strategy_name,
            "question_id": item["id"],
            "question": question,
            "answerable": item["answerable"],
            "relevant_files": json.dumps(relevant_files, ensure_ascii=False),
            "initial_chunk_files": json.dumps(initial_chunk_files, ensure_ascii=False),
            "initial_document_ranking": json.dumps(initial_ranking, ensure_ascii=False),
            "expanded_chunk_files": json.dumps(expanded_chunk_files, ensure_ascii=False),
            "expanded_document_ranking": json.dumps(expanded_ranking, ensure_ascii=False),
            "initial_chunk_ids": json.dumps(initial_ids, ensure_ascii=False),
            "expanded_chunk_ids": json.dumps(expanded_ids, ensure_ascii=False),
            "expanded_chunk_count": len(expanded_chunks),
            "additional_chunks_after_expansion": max(0, len(expanded_chunks) - len(initial_chunks)),
            "document_ranking_unchanged_after_expansion": ranking_unchanged,
            "initial_recall_at_3": initial_recall,
            "expanded_recall_at_3": expanded_recall,
            "initial_reciprocal_rank": initial_mrr,
            "expanded_reciprocal_rank": expanded_mrr,
            "initial_retrieve_latency_ms": round(initial_ms, 2),
            "expanded_pipeline_latency_ms": round(expanded_ms, 2),
        })

    answerable_count = len(initial_recalls)
    summary = {
        "strategy": strategy_name,
        "answerable_question_count": answerable_count,
        "retrieval_depth_chunks": RETRIEVAL_DEPTH,
        "recall_cutoff_unique_documents": K,
        "hybrid_search": True,
        "cross_encoder": True,
        "context_neighbors": CONTEXT_NEIGHBORS,
        "initial_retrieval": {
            "recall_at_3": statistics.mean(initial_recalls) if initial_recalls else 0.0,
            "mrr": statistics.mean(initial_rrs) if initial_rrs else 0.0,
            "mean_retrieve_latency_ms": round(statistics.mean(initial_latencies), 2) if initial_latencies else 0.0,
            "median_retrieve_latency_ms": round(statistics.median(initial_latencies), 2) if initial_latencies else 0.0,
        },
        "expanded_pipeline": {
            "recall_at_3": statistics.mean(expanded_recalls) if expanded_recalls else 0.0,
            "mrr": statistics.mean(expanded_rrs) if expanded_rrs else 0.0,
            "mean_retrieve_latency_ms": round(statistics.mean(expanded_pipeline_latencies), 2) if expanded_pipeline_latencies else 0.0,
            "median_retrieve_latency_ms": round(statistics.median(expanded_pipeline_latencies), 2) if expanded_pipeline_latencies else 0.0,
        },
        "document_ranking_mismatches_after_expansion": ranking_mismatches,
        "timing_note": (
            "Each latency measures a complete retrieve() call. The expanded "
            "pipeline latency includes retrieval plus context expansion; it is "
            "not an isolated measurement of expansion overhead. The first call "
            "may include model/index initialization."
        ),
    }
    return summary, details


def main() -> None:
    dataset = load_dataset()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    all_details: list[dict[str, Any]] = []

    for strategy_name, config in STRATEGIES.items():
        index_path = PROJECT_ROOT / config["index_path"]
        metadata_path = PROJECT_ROOT / config["metadata_path"]
        if not index_path.exists():
            raise FileNotFoundError(f"Missing FAISS index: {index_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Missing metadata file: {metadata_path}")

        print(f"Evaluating {strategy_name}...")
        summary, details = evaluate_strategy(strategy_name, config, dataset)
        summaries.append(summary)
        all_details.extend(details)

    results = {
        "dataset": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
        "retrieval_depth_chunks": RETRIEVAL_DEPTH,
        "recall_cutoff_unique_documents": K,
        "ranking_unit": "unique source document",
        "strategies": summaries,
        "query_results": all_details,
    }

    json_path = OUTPUT_DIR / "fair_chunking_evaluation.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    csv_path = OUTPUT_DIR / "fair_chunking_evaluation.csv"
    if all_details:
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(all_details[0].keys()))
            writer.writeheader()
            writer.writerows(all_details)

    print("\n" + "=" * 72)
    print("FAIR CHUNKING RETRIEVAL EVALUATION")
    print("=" * 72)
    for summary in summaries:
        initial = summary["initial_retrieval"]
        expanded = summary["expanded_pipeline"]
        print(f"\nStrategy: {summary['strategy']}")
        print(f"  Initial Recall@{K}: {initial['recall_at_3']:.3f}")
        print(f"  Initial MRR:        {initial['mrr']:.3f}")
        print(f"  Expanded Recall@{K}: {expanded['recall_at_3']:.3f}")
        print(f"  Expanded MRR:        {expanded['mrr']:.3f}")
        print(
            "  Ranking mismatches after expansion: "
            f"{summary['document_ranking_mismatches_after_expansion']}"
        )

    print("\nLatency values are complete retrieve() call timings, not isolated expansion cost.")
    print(f"JSON results: {json_path}")
    print(f"CSV results:  {csv_path}")


if __name__ == "__main__":
    main()
