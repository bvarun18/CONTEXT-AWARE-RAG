
"""Compare no expansion, strict same-section expansion, and adjacent-section expansion.

This experiment does not rebuild or modify existing indexes or records.
It writes to separate output files so previous experiment results are preserved.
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

CANDIDATE_K = 10
FINAL_K = 5
RECALL_K = 3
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

# Each mode uses the same retrieval configuration.
EXPANSION_MODES = {
    "no_expansion": {
        "expand_context": False,
        "same_section_only": True,
    },
    "strict_same_section": {
        "expand_context": True,
        "same_section_only": True,
    },
    "adjacent_sections": {
        "expand_context": True,
        "same_section_only": False,
    },
}


def unique_in_order(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def chunk_id(chunk: dict[str, Any]) -> str:
    return str(chunk.get("chunk_id") or chunk.get("record_id") or "")


def doc_names(chunks: list[dict[str, Any]]) -> list[str]:
    return [
        str(chunk.get("file_name") or "Unknown source")
        for chunk in chunks
    ]


def reciprocal_rank(
    ranking: list[str],
    relevant_files: list[str],
) -> float:
    relevant = set(relevant_files)

    for rank, name in enumerate(ranking, 1):
        if name in relevant:
            return 1.0 / rank

    return 0.0


def mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def load_dataset() -> list[dict[str, Any]]:
    with DATASET_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list) or not data:
        raise ValueError("Evaluation dataset must be a non-empty JSON list.")

    required = {"id", "question", "relevant_files", "answerable"}

    for item in data:
        missing = required - item.keys()

        if missing:
            raise ValueError(
                f"Question {item.get('id')} missing {sorted(missing)}"
            )

        if not isinstance(item["relevant_files"], list):
            raise ValueError(
                f"Question {item['id']} relevant_files must be a list"
            )

    return data


def call_retrieval(
    question: str,
    config: dict[str, str],
    mode: str,
) -> tuple[list[dict[str, Any]], float]:
    settings = EXPANSION_MODES[mode]

    started = time.perf_counter()

    result = retrieve(
        question,
        index_path=str(PROJECT_ROOT / config["index_path"]),
        metadata_path=str(PROJECT_ROOT / config["metadata_path"]),
        candidate_k=CANDIDATE_K,
        final_k=FINAL_K,
        hybrid_search=True,
        use_cross_encoder=True,
        expand_context=settings["expand_context"],
        context_neighbors=CONTEXT_NEIGHBORS,
        context_same_section_only=settings["same_section_only"],
    )

    elapsed_ms = (time.perf_counter() - started) * 1000

    return result, elapsed_ms


def evaluate_strategy(
    strategy_name: str,
    config: dict[str, str],
    dataset: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:

    # Warm up every mode once. Warmup timings are excluded.
    warmup_question = dataset[0]["question"]

    for mode in EXPANSION_MODES:
        call_retrieval(warmup_question, config, mode)

    rows = []

    metrics = {
        mode: {
            "recalls": [],
            "mrrs": [],
            "latencies": [],
        }
        for mode in EXPANSION_MODES
    }

    added_counts = {
        mode: []
        for mode in ("strict_same_section", "adjacent_sections")
    }

    unchanged_counts = {
        mode: 0
        for mode in ("strict_same_section", "adjacent_sections")
    }

    for item in dataset:
        question = item["question"]

        # Run all three modes for the same question.
        results = {}
        latencies = {}

        for mode in EXPANSION_MODES:
            results[mode], latencies[mode] = call_retrieval(
                question,
                config,
                mode,
            )

        baseline = results["no_expansion"]
        baseline_ids = {
            chunk_id(chunk)
            for chunk in baseline
            if chunk_id(chunk)
        }

        baseline_ranking = unique_in_order(doc_names(baseline))

        mode_details = {}

        for mode, chunks in results.items():
            ranking = unique_in_order(doc_names(chunks))

            recall = recall_at_k(
                ranking,
                item["relevant_files"],
                RECALL_K,
            )

            mrr = reciprocal_rank(
                ranking,
                item["relevant_files"],
            )

            metrics[mode]["latencies"].append(latencies[mode])

            if item["answerable"]:
                metrics[mode]["recalls"].append(recall)
                metrics[mode]["mrrs"].append(mrr)

            ids = [
                chunk_id(chunk)
                for chunk in chunks
                if chunk_id(chunk)
            ]

            additional_chunks = []

            if mode != "no_expansion":
                additional_chunks = [
                    chunk
                    for chunk in chunks
                    if chunk_id(chunk)
                    and chunk_id(chunk) not in baseline_ids
                ]

            same_ranking = ranking == baseline_ranking

            if mode != "no_expansion":
                added_counts[mode].append(len(additional_chunks))

                if same_ranking:
                    unchanged_counts[mode] += 1

            mode_details[mode] = {
                "chunk_count": len(chunks),
                "document_ranking": ranking,
                "recall_at_3": recall,
                "mrr": mrr,
                "latency_ms": round(latencies[mode], 2),
                "additional_unique_chunks_vs_baseline": len(
                    additional_chunks
                ),
                "additional_chunk_details": [
                    {
                        "chunk_id": chunk_id(chunk),
                        "file_name": chunk.get("file_name"),
                        "section_heading": chunk.get("section_heading"),
                        "chunk_index": chunk.get("chunk_index"),
                    }
                    for chunk in additional_chunks
                ],
                "document_ranking_unchanged_vs_baseline": same_ranking,
            }

        rows.append({
            "strategy": strategy_name,
            "question_id": item["id"],
            "question": question,
            "answerable": item["answerable"],
            "relevant_files": json.dumps(
                item["relevant_files"],
                ensure_ascii=False,
            ),
            "no_expansion_chunk_count": mode_details[
                "no_expansion"
            ]["chunk_count"],
            "strict_expansion_chunk_count": mode_details[
                "strict_same_section"
            ]["chunk_count"],
            "adjacent_expansion_chunk_count": mode_details[
                "adjacent_sections"
            ]["chunk_count"],
            "strict_additional_chunks": mode_details[
                "strict_same_section"
            ]["additional_unique_chunks_vs_baseline"],
            "adjacent_additional_chunks": mode_details[
                "adjacent_sections"
            ]["additional_unique_chunks_vs_baseline"],
            "no_expansion_document_ranking": json.dumps(
                mode_details["no_expansion"]["document_ranking"],
                ensure_ascii=False,
            ),
            "strict_document_ranking": json.dumps(
                mode_details["strict_same_section"]["document_ranking"],
                ensure_ascii=False,
            ),
            "adjacent_document_ranking": json.dumps(
                mode_details["adjacent_sections"]["document_ranking"],
                ensure_ascii=False,
            ),
            "no_expansion_recall_at_3": mode_details[
                "no_expansion"
            ]["recall_at_3"],
            "strict_recall_at_3": mode_details[
                "strict_same_section"
            ]["recall_at_3"],
            "adjacent_recall_at_3": mode_details[
                "adjacent_sections"
            ]["recall_at_3"],
            "no_expansion_mrr": mode_details["no_expansion"]["mrr"],
            "strict_mrr": mode_details["strict_same_section"]["mrr"],
            "adjacent_mrr": mode_details["adjacent_sections"]["mrr"],
            "no_expansion_latency_ms": mode_details[
                "no_expansion"
            ]["latency_ms"],
            "strict_latency_ms": mode_details[
                "strict_same_section"
            ]["latency_ms"],
            "adjacent_latency_ms": mode_details[
                "adjacent_sections"
            ]["latency_ms"],
            "strict_added_chunk_details": json.dumps(
                mode_details["strict_same_section"][
                    "additional_chunk_details"
                ],
                ensure_ascii=False,
            ),
            "adjacent_added_chunk_details": json.dumps(
                mode_details["adjacent_sections"][
                    "additional_chunk_details"
                ],
                ensure_ascii=False,
            ),
        })

    summaries = {}

    for mode in EXPANSION_MODES:
        summaries[mode] = {
            "answerable_question_count": len(
                metrics[mode]["recalls"]
            ),
            "recall_at_3": mean(metrics[mode]["recalls"]),
            "mrr": mean(metrics[mode]["mrrs"]),
            "mean_latency_ms": mean(metrics[mode]["latencies"]),
            "median_latency_ms": (
                statistics.median(metrics[mode]["latencies"])
                if metrics[mode]["latencies"]
                else 0.0
            ),
        }

    expansion_summary = {}

    for mode in ("strict_same_section", "adjacent_sections"):
        counts = added_counts[mode]

        expansion_summary[mode] = {
            "questions_with_added_chunks": sum(
                count > 0 for count in counts
            ),
            "total_additional_unique_chunks": sum(counts),
            "mean_additional_chunks_per_question": mean(counts),
            "document_ranking_unchanged_questions": unchanged_counts[
                mode
            ],
        }

    summary = {
        "strategy": strategy_name,
        "settings": {
            "candidate_k_per_retriever": CANDIDATE_K,
            "final_k_before_expansion": FINAL_K,
            "recall_cutoff_unique_documents": RECALL_K,
            "context_neighbors": CONTEXT_NEIGHBORS,
            "hybrid_search": True,
            "cross_encoder": True,
            "warmup_calls_per_mode": 1,
        },
        "modes": summaries,
        "expansion_comparison": expansion_summary,
        "timing_note": (
            "One warmup call per mode is excluded. Each latency is the "
            "complete retrieve() call. Expansion timings include retrieval "
            "and expansion, not isolated expansion overhead."
        ),
        "metric_note": (
            "Recall@3 and MRR measure unique-document ranking. Expansion "
            "adds chunks after initial retrieval; it does not rerank them. "
            "Additional chunks are counted against the no-expansion result. "
            "The dataset has file-level relevance labels, not chunk-level "
            "relevance labels, so added-chunk usefulness cannot be proven "
            "from these metrics alone."
        ),
    }

    return summary, rows


def main():
    dataset = load_dataset()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    all_rows = []

    for strategy_name, config in STRATEGIES.items():
        for key in ("index_path", "metadata_path"):
            path = PROJECT_ROOT / config[key]

            if not path.exists():
                raise FileNotFoundError(
                    f"Missing {key}: {path}"
                )

        print(
            f"\nRunning three-mode context expansion experiment: "
            f"{strategy_name}"
        )

        summary, rows = evaluate_strategy(
            strategy_name,
            config,
            dataset,
        )

        all_summaries.append(summary)
        all_rows.extend(rows)

    output = {
        "dataset": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
        "purpose": (
            "Compare no expansion, strict same-section expansion, "
            "and adjacent-section expansion."
        ),
        "strategies": all_summaries,
        "query_results": all_rows,
    }

    # New filenames: previous experiment outputs remain untouched.
    json_path = OUTPUT_DIR / "context_expansion_comparison.json"
    csv_path = OUTPUT_DIR / "context_expansion_comparison.csv"

    json_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(all_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n" + "=" * 72)
    print("THREE-MODE CONTEXT EXPANSION COMPARISON")
    print("=" * 72)

    for summary in all_summaries:
        print(f"\nStrategy: {summary['strategy']}")

        for mode, values in summary["modes"].items():
            print(f"\n  {mode}")
            print(
                f"    Recall@3: {values['recall_at_3']:.3f}"
            )
            print(
                f"    MRR: {values['mrr']:.3f}"
            )
            print(
                f"    Mean latency: {values['mean_latency_ms']:.2f} ms"
            )

        for mode, values in summary["expansion_comparison"].items():
            print(f"\n  {mode} additions")
            print(
                f"    Questions with added chunks: "
                f"{values['questions_with_added_chunks']}/{len(dataset)}"
            )
            print(
                f"    Total additional unique chunks: "
                f"{values['total_additional_unique_chunks']}"
            )
            print(
                f"    Mean added chunks/question: "
                f"{values['mean_additional_chunks_per_question']:.2f}"
            )
            print(
                f"    Document ranking unchanged: "
                f"{values['document_ranking_unchanged_questions']}/"
                f"{len(dataset)}"
            )

    print("\nOutput files:")
    print(f"  JSON: {json_path}")
    print(f"  CSV:  {csv_path}")

    print(
        "\nNote: fixed-size has only 7 indexed chunks, so its "
        "candidate pool is smaller than the other strategies."
    )


if __name__ == "__main__":
    main()
