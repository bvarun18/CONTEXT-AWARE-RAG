"""Compare generated answer quality with and without context expansion.

This experiment does not modify indexes, metadata, source records, or
existing evaluation results. It supports checkpointing and resuming.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

from src.generation.answer_generator import (
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    INSUFFICIENT_EVIDENCE,
    _is_explicit_abstention,
    generate_answer,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "questions.json"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "results"
    / "answer_quality_context_expansion_verifier_v3"
)

CHECKPOINT_PATH = OUTPUT_DIR / "answer_quality_checkpoint.json"
JSON_PATH = OUTPUT_DIR / "answer_quality_experiment.json"
CSV_PATH = OUTPUT_DIR / "answer_quality_experiment.csv"

CANDIDATE_K = 10
TOP_K = 5
CONTEXT_NEIGHBORS = 1
CONTEXT_SIMILARITY_THRESHOLD = 0.35

CONDITIONS = {
    "baseline_no_expansion": {
        "expand_context": False,
        "context_same_section_only": False,
    },
    "filtered_adjacent_expansion": {
        "expand_context": True,
        "context_same_section_only": False,
    },
}


def load_dataset() -> list[dict[str, Any]]:
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Dataset must be a non-empty JSON list.")

    required = {
        "id",
        "question",
        "expected_answer",
        "answerable",
        "relevant_files",
    }

    for item in dataset:
        missing = required - item.keys()
        if missing:
            raise ValueError(
                f"Question {item.get('id')} is missing: {sorted(missing)}"
            )

    return dataset


def load_checkpoint() -> list[dict[str, Any]]:
    if not CHECKPOINT_PATH.exists():
        return []

    with CHECKPOINT_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    return data.get("results", [])


def save_checkpoint(results: list[dict[str, Any]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "experiment": "answer_quality_context_expansion",
        "results": results,
    }

    temporary_path = CHECKPOINT_PATH.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    temporary_path.replace(CHECKPOINT_PATH)


def is_abstention(answer: str) -> bool:
    if not isinstance(answer, str):
        return False

    return (
        answer.strip() == INSUFFICIENT_EVIDENCE
        or _is_explicit_abstention(answer)
    )


def build_result(
    item: dict[str, Any],
    condition: str,
    output: dict[str, Any],
    elapsed_ms: float,
) -> dict[str, Any]:

    answer = output.get("answer", "")
    sources = output.get("sources") or []

    source_texts = [
        str(source.get("text") or "")
        for source in sources
    ]

    evidence_text = "\n".join(source_texts)

    evidence_words = len(evidence_text.split())
    evidence_characters = len(evidence_text)

    abstained = is_abstention(answer)

    return {
        "question_id": item["id"],
        "question": item["question"],
        "condition": condition,
        "answerable": item["answerable"],
        "expected_answer": item["expected_answer"],
        "generated_answer": answer,
        "abstained": abstained,
        "abstention_correct": (
            abstained == (not item["answerable"])
        ),
        "answer_verified": bool(output.get("answer_verified", False)),
        "grounded": bool(output.get("grounded", False)),
        "model": output.get("model", DEFAULT_MODEL),
        "source_count": len(sources),
        "source_files": list(dict.fromkeys(
            str(source.get("file_name", "Unknown source"))
            for source in sources
        )),
        "evidence_characters": evidence_characters,
        "evidence_words": evidence_words,
        "latency_ms": round(elapsed_ms, 2),
        "status": "completed",
        "error": "",
        "correctness_review": "",
        "review_notes": "",
        "sources": sources,
    }


def run_condition(
    item: dict[str, Any],
    condition: str,
) -> dict[str, Any]:

    settings = CONDITIONS[condition]

    print(f"\n  Condition: {condition}")
    print(f"  Question: {item['id']}")

    started = time.perf_counter()

    output = generate_answer(
        question=item["question"],
        top_k=TOP_K,
        candidate_k=CANDIDATE_K,
        use_cross_encoder=True,
        model=DEFAULT_MODEL,
        ollama_url=DEFAULT_OLLAMA_URL,
        index_path=str(
            PROJECT_ROOT / "data" / "processed" / "chunks_faiss.index"
        ),
        raise_on_evidence_selection_error=True,
        metadata_path=str(
            PROJECT_ROOT
            / "data"
            / "processed"
            / "chunks_faiss_metadata.json"
        ),
        expand_context=settings["expand_context"],
        context_neighbors=CONTEXT_NEIGHBORS,
        context_same_section_only=settings[
            "context_same_section_only"
        ],
        context_similarity_threshold=CONTEXT_SIMILARITY_THRESHOLD,
    )

    elapsed_ms = (time.perf_counter() - started) * 1000

    return build_result(
        item=item,
        condition=condition,
        output=output,
        elapsed_ms=elapsed_ms,
    )


def save_csv(results: list[dict[str, Any]]) -> None:
    if not results:
        return

    columns = [
        "question_id",
        "question",
        "condition",
        "answerable",
        "expected_answer",
        "generated_answer",
        "abstained",
        "abstention_correct",
        "answer_verified",
        "grounded",
        "source_count",
        "source_files",
        "evidence_characters",
        "evidence_words",
        "latency_ms",
        "status",
        "error",
        "correctness_review",
        "review_notes",
    ]

    with CSV_PATH.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            extrasaction="ignore",
        )

        writer.writeheader()

        for result in results:
            row = dict(result)
            row["source_files"] = json.dumps(
                row.get("source_files", []),
                ensure_ascii=False,
            )
            writer.writerow(row)


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {}

    for condition in CONDITIONS:
        completed = [
            result
            for result in results
            if result["condition"] == condition
            and result["status"] == "completed"
        ]

        answerable = [
            result for result in completed
            if result["answerable"]
        ]

        unanswerable = [
            result for result in completed
            if not result["answerable"]
        ]

        latencies = [
            result["latency_ms"] for result in completed
        ]

        summary[condition] = {
            "completed_questions": len(completed),
            "answerable_questions": len(answerable),
            "unanswerable_questions": len(unanswerable),
            "citation_verification_rate": (
                sum(r["answer_verified"] for r in completed)
                / len(completed)
                if completed else 0.0
            ),
            "answerable_verification_rate": (
                sum(r["answer_verified"] for r in answerable)
                / len(answerable)
                if answerable else 0.0
            ),
            "unanswerable_abstention_accuracy": (
                sum(r["abstention_correct"] for r in unanswerable)
                / len(unanswerable)
                if unanswerable else 0.0
            ),
            "mean_latency_ms": (
                statistics.mean(latencies) if latencies else 0.0
            ),
            "mean_evidence_words": (
                statistics.mean(
                    r["evidence_words"] for r in completed
                )
                if completed else 0.0
            ),
        }

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--question-ids",
        type=str,
        default="",
        help="Comma-separated question IDs, e.g. Q01,Q05. "
             "Leave empty to run the complete dataset.",
    )

    args = parser.parse_args()

    dataset = load_dataset()

    if args.question_ids.strip():
        requested_ids = {
            value.strip()
            for value in args.question_ids.split(",")
            if value.strip()
        }

        dataset = [
            item for item in dataset
            if item["id"] in requested_ids
        ]

        found_ids = {item["id"] for item in dataset}
        missing_ids = requested_ids - found_ids

        if missing_ids:
            raise ValueError(
                f"Question IDs not found: {sorted(missing_ids)}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = load_checkpoint()

    completed_keys = {
        (r["question_id"], r["condition"])
        for r in results
        if r.get("status") == "completed"
    }

    total = len(dataset) * len(CONDITIONS)
    processed = len(completed_keys)

    print("=" * 65)
    print("ANSWER QUALITY: CONTEXT EXPANSION EXPERIMENT")
    print("=" * 65)
    print(f"Questions selected: {len(dataset)}")
    print(f"Conditions: {len(CONDITIONS)}")
    print(f"Total evaluations: {total}")
    print(f"Already completed: {processed}")
    print(f"Answer model: {DEFAULT_MODEL}")
    print(f"Candidate K: {CANDIDATE_K}")
    print(f"Top K: {TOP_K}")
    print(f"Expansion threshold: {CONTEXT_SIMILARITY_THRESHOLD}")

    for item in dataset:
        for condition in CONDITIONS:
            key = (item["id"], condition)

            if key in completed_keys:
                print(f"\nSkipping completed: {key}")
                continue

            print(
                f"\nProgress: {processed + 1}/{total}"
            )

            try:
                result = run_condition(item, condition)

            except Exception as exc:
                print(f"ERROR for {key}: {exc}")

                result = {
                    "question_id": item["id"],
                    "question": item["question"],
                    "condition": condition,
                    "answerable": item["answerable"],
                    "expected_answer": item["expected_answer"],
                    "status": "error",
                    "error": str(exc),
                }

            results = [
                r for r in results
                if (
                    r.get("question_id"),
                    r.get("condition"),
                ) != key
            ]

            results.append(result)

            # Save after every condition.
            save_checkpoint(results)
            save_csv(results)

            if result["status"] == "completed":
                processed += 1
                print(
                    f"Completed {key}; "
                    f"latency={result['latency_ms']:.2f} ms; "
                    f"verified={result['answer_verified']}; "
                    f"abstained={result['abstained']}"
                )

    summary = summarize(results)

    final_output = {
        "experiment": "Answer quality comparison with and without "
                      "filtered adjacent-section context expansion",
        "dataset": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
        "settings": {
            "answer_model": DEFAULT_MODEL,
            "candidate_k": CANDIDATE_K,
            "top_k": TOP_K,
            "hybrid_search": True,
            "cross_encoder": True,
            "context_neighbors": CONTEXT_NEIGHBORS,
            "context_similarity_threshold": (
                CONTEXT_SIMILARITY_THRESHOLD
            ),
            "expansion_conditions": CONDITIONS,
        },
        "metric_notes": {
            "answer_verified": (
                "Checks citation validity and semantic citation support; "
                "it does not establish reference-answer correctness."
            ),
            "evidence_size": (
                "Word and character counts of the final selected source "
                "text returned by the generator."
            ),
            "correctness_review": (
                "Intentionally left blank for human semantic assessment "
                "against expected_answer."
            ),
            "latency": (
                "End-to-end generate_answer latency, including retrieval, "
                "evidence selection, generation, and verification."
            ),
        },
        "summary": summary,
        "results": results,
    }

    JSON_PATH.write_text(
        json.dumps(final_output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    save_csv(results)

    print("\n" + "=" * 65)
    print("EXPERIMENT SUMMARY")
    print("=" * 65)

    for condition, metrics in summary.items():
        print(f"\n{condition}")

        for metric, value in metrics.items():
            if isinstance(value, float):
                print(f"  {metric}: {value:.3f}")
            else:
                print(f"  {metric}: {value}")

    print("\nSaved results:")
    print(JSON_PATH)
    print(CSV_PATH)
    print(CHECKPOINT_PATH)


if __name__ == "__main__":
    main()