
"""Repeatable smoke evaluation for the end-to-end RAG pipeline."""

import json
import re
import statistics
import time
from pathlib import Path

from src.generation.answer_generator import generate_answer

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "results"
    / "end_to_end_evaluation.json"
)

QUESTIONS = [
    {
        "id": "E01",
        "question": "What is retrieval-augmented generation (RAG)?",
        "answerable": True,
    },
    {
        "id": "E02",
        "question": "What is the purpose of evaluating retrieval quality?",
        "answerable": True,
    },
    {
        "id": "E03",
        "question": "Why can preserving document headings help retrieval?",
        "answerable": True,
    },
    {
        "id": "E04",
        "question": "What is the difference between dense retrieval and BM25?",
        "answerable": True,
    },
    {
        "id": "E05",
        "question": "What was the exact revenue of the company in 2025?",
        "answerable": False,
    },
]


def citation_ids(answer):
    """Extract numeric citations such as [1], [2] and grouped [1, 2, 3]."""
    found = set()

    for group in re.findall(r"\[((?:\s*\d+\s*,?)+)\]", answer):
        found.update(
            int(value)
            for value in re.findall(r"\d+", group)
        )

    return sorted(found)


def malformed_citations(answer):
    """Find bracketed numeric references that are not valid citations."""
    malformed = []

    for content in re.findall(r"\[([^\[\]]+)\]", answer):
        content = content.strip()

        # Valid formats: [1], [2, 3], [1, 2, 3]
        if re.fullmatch(r"\d+(?:\s*,\s*\d+)*", content):
            continue

        # Detect malformed numeric references such as [1:1], [1;2], [1,].
        if re.search(r"\d", content):
            malformed.append(f"[{content}]")

    return malformed


def looks_like_abstention(answer):
    """Heuristic only: detect common phrases used to decline an answer."""
    text = answer.lower()

    phrases = (
        "don't have enough",
        "do not have enough",
        "couldn't find enough",
        "cannot determine",
        "can't determine",
        "insufficient evidence",
        "not enough information",
        "does not contain enough",
        "does not contain any information",
        "unable to determine",
        "cannot provide",
        "can't provide",
    )

    return any(phrase in text for phrase in phrases)


def main():
    records = []

    for item in QUESTIONS:
        print(f"\nEvaluating {item['id']}: {item['question']}")
        start = time.perf_counter()

        try:
            result = generate_answer(
                item["question"],
                top_k=3,
            )

            latency = round(time.perf_counter() - start, 3)

            sources = result.get("sources", [])
            answer = result["answer"]

            cited_ids = citation_ids(answer)
            malformed_ids = malformed_citations(answer)

            valid_source_ids = {
                source["citation_id"]
                for source in sources
                if "citation_id" in source
            }

            record = {
                **item,
                "answer": answer,
                "sources": sources,

                # This is the generator's flag, not verified groundedness.
                "grounded_flag": result["grounded"],

                "latency_seconds": latency,

                # Citation information.
                "citation_ids": cited_ids,
                "citation_ids_valid": (
                    bool(cited_ids)
                    and all(
                        citation in valid_source_ids
                        for citation in cited_ids
                    )
                ),

                # Malformed citation information.
                "malformed_citations": malformed_ids,
                "malformed_citation_count": len(malformed_ids),

                "has_sources": bool(sources),
                "inline_citation_present": bool(cited_ids),

                "abstention_detected": (
                    looks_like_abstention(answer)
                    if not item["answerable"]
                    else None
                ),

                "manual_review_required": True,
            }

            print("Answer:", answer)
            print(f"Latency: {latency:.2f} seconds")
            print("Citation IDs:", cited_ids)
            print("Citation IDs valid:", record["citation_ids_valid"])
            print("Malformed citations:", malformed_ids)

        except Exception as exc:
            latency = round(time.perf_counter() - start, 3)

            record = {
                **item,
                "error": f"{type(exc).__name__}: {exc}",
                "latency_seconds": latency,
                "manual_review_required": True,
            }

            print("ERROR:", record["error"])

        records.append(record)

    successful = [
        record for record in records
        if "error" not in record
    ]

    failed_count = len(QUESTIONS) - len(successful)

    latencies = [
        record["latency_seconds"]
        for record in successful
    ]

    answerable_results = [
        record for record in successful
        if record["answerable"]
    ]

    unanswerable_results = [
        record for record in successful
        if not record["answerable"]
    ]

    answerable_with_citations = sum(
        record["inline_citation_present"]
        for record in answerable_results
    )

    results_with_valid_citations = sum(
        record["citation_ids_valid"]
        for record in successful
    )

    results_with_malformed_citations = sum(
        bool(record.get("malformed_citations", []))
        for record in successful
    )

    total_malformed_citations = sum(
        record.get("malformed_citation_count", 0)
        for record in successful
    )

    correct_abstentions = sum(
        record.get("abstention_detected", False)
        for record in unanswerable_results
    )

    report = {
        "model": "llama3.2:3b",
        "question_count": len(QUESTIONS),
        "successful_count": len(successful),
        "failed_count": failed_count,

        "mean_latency_seconds": (
            round(statistics.mean(latencies), 3)
            if latencies else None
        ),

        "median_latency_seconds": (
            round(statistics.median(latencies), 3)
            if latencies else None
        ),

        "answerable_question_count": len(answerable_results),
        "answerable_with_inline_citations": answerable_with_citations,

        "citation_coverage": (
            round(
                answerable_with_citations / len(answerable_results),
                3,
            )
            if answerable_results else None
        ),

        "results_with_valid_citation_ids": results_with_valid_citations,

        "results_with_malformed_citations": (
            results_with_malformed_citations
        ),

        "total_malformed_citations": total_malformed_citations,

        "correct_abstentions_detected": correct_abstentions,
        "unanswerable_question_count": len(unanswerable_results),

        "note": (
            "Citation ID checks verify identifier consistency only. "
            "Malformed citation checks verify citation formatting. "
            "Neither metric verifies factual correctness or evidence support. "
            "Abstention detection is a phrase-based heuristic. "
            "Manual review is required to assess groundedness."
        ),

        "results": records,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("END-TO-END EVALUATION SUMMARY")
    print("=" * 60)

    print(
        f"Questions completed: "
        f"{len(successful)}/{len(QUESTIONS)}"
    )

    print(f"Failed questions: {failed_count}")

    if latencies:
        print(
            f"Mean latency: "
            f"{statistics.mean(latencies):.3f} seconds"
        )

        print(
            f"Median latency: "
            f"{statistics.median(latencies):.3f} seconds"
        )

    if answerable_results:
        print(
            "Answerable questions with inline citations: "
            f"{answerable_with_citations}/{len(answerable_results)} "
            f"({answerable_with_citations / len(answerable_results):.1%})"
        )

    print(
        "Results with valid citation IDs: "
        f"{results_with_valid_citations}/{len(successful)}"
    )

    print(
        "Questions with malformed citations: "
        f"{results_with_malformed_citations}/{len(successful)}"
    )

    print(
        f"Total malformed citations: "
        f"{total_malformed_citations}"
    )

    if unanswerable_results:
        print(
            "Abstentions detected for unanswerable questions: "
            f"{correct_abstentions}/{len(unanswerable_results)}"
        )

    print(f"\nSaved report: {OUTPUT_PATH}")
    print("Note: Automated checks do not prove evidence support.")


if __name__ == "__main__":
    main()
