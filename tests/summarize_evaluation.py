
"""Combine automated RAG results with the manual grounding review."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "data" / "evaluation" / "results"

REPORT_PATH = RESULTS_DIR / "end_to_end_evaluation.json"
REVIEW_PATH = RESULTS_DIR / "manual_grounding_review.csv"
OUTPUT_PATH = RESULTS_DIR / "final_evaluation_summary.json"


def percentage(numerator, denominator):
    if denominator == 0:
        return None
    return round(100 * numerator / denominator, 2)


def count_labels(rows, field):
    """Count completed manual labels, ignoring blank and n/a values."""
    counts = {"yes": 0, "partial": 0, "no": 0}
    for row in rows:
        label = row.get(field, "").strip().lower()
        if label in counts:
            counts[label] += 1
    return counts


def main():
    if not REPORT_PATH.exists():
        raise FileNotFoundError(f"Evaluation report not found: {REPORT_PATH}")

    if not REVIEW_PATH.exists():
        raise FileNotFoundError(
            f"Manual review not found: {REVIEW_PATH}\n"
            "Create and complete the manual grounding review CSV first."
        )

    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    with REVIEW_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        review_rows = list(csv.DictReader(file))

    review_by_id = {
        row["question_id"].strip(): row
        for row in review_rows
        if row.get("question_id", "").strip()
    }

    results = report.get("results", [])
    expected_ids = {row["id"] for row in results}
    missing_ids = expected_ids - set(review_by_id)

    if missing_ids:
        raise ValueError(
            "Manual review is missing question IDs: "
            + ", ".join(sorted(missing_ids))
        )

    answerable = [
        row for row in results
        if row.get("answerable") is True
    ]
    unanswerable = [
        row for row in results
        if row.get("answerable") is False
    ]

    answerable_reviews = [
        review_by_id[row["id"]] for row in answerable
    ]
    unanswerable_reviews = [
        review_by_id[row["id"]] for row in unanswerable
    ]

    answer_support = count_labels(
        answerable_reviews, "answer_supported"
    )
    citation_support = count_labels(
        answerable_reviews, "citations_support_claims"
    )
    abstention_quality = count_labels(
        unanswerable_reviews, "abstention_appropriate"
    )

    successful = report.get("successful_count", 0)
    question_count = report.get("question_count", len(results))

    summary = {
        "model": report.get("model"),
        "question_count": question_count,
        "successful_count": successful,
        "failed_count": report.get("failed_count"),
        "execution_success_rate_percent": percentage(
            successful, question_count
        ),
        "mean_latency_seconds": report.get("mean_latency_seconds"),
        "median_latency_seconds": report.get("median_latency_seconds"),
        "automated_metrics": {
            "answerable_question_count": len(answerable),
            "answerable_with_inline_citations": report.get(
                "answerable_with_inline_citations"
            ),
            "citation_coverage_percent": (
                percentage(
                    report.get("answerable_with_inline_citations", 0),
                    len(answerable),
                )
                if answerable else None
            ),
            "results_with_valid_citation_ids": report.get(
                "results_with_valid_citation_ids"
            ),
        },
        "manual_review": {
            "answer_support_counts": answer_support,
            "fully_supported_percent": percentage(
                answer_support["yes"], len(answerable_reviews)
            ),
            "partially_supported_percent": percentage(
                answer_support["partial"], len(answerable_reviews)
            ),
            "citation_support_counts": citation_support,
            "citations_fully_supported_percent": percentage(
                citation_support["yes"], len(answerable_reviews)
            ),
            "abstention_quality_counts": abstention_quality,
            "appropriate_abstention_percent": percentage(
                abstention_quality["yes"], len(unanswerable_reviews)
            ),
            "reviewed_question_count": sum(
                bool(review_by_id[row["id"]].get("answer_supported", "").strip())
                or bool(review_by_id[row["id"]].get("citations_support_claims", "").strip())
                or bool(review_by_id[row["id"]].get("abstention_appropriate", "").strip())
                for row in results
            ),
        },
        "limitations": [
            "Citation ID validity does not prove that cited passages support claims.",
            "Manual metrics depend on the accuracy of the human review labels.",
            "The evaluation uses a small five-question sample.",
            "Latency measurements may vary with model initialization and system load.",
        ],
    }

    OUTPUT_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 55)
    print("FINAL RAG EVALUATION SUMMARY")
    print("=" * 55)
    print(
        f"Execution success: {successful}/{question_count} "
        f"({summary['execution_success_rate_percent']}%)"
    )
    print(
        "Citation coverage: "
        f"{summary['automated_metrics']['citation_coverage_percent']}%"
    )
    print(
        "Fully supported answers: "
        f"{answer_support['yes']}/{len(answerable_reviews)} "
        f"({summary['manual_review']['fully_supported_percent']}%)"
    )
    print(
        "Partially supported answers: "
        f"{answer_support['partial']}/{len(answerable_reviews)}"
    )
    print(
        "Fully supported citations: "
        f"{citation_support['yes']}/{len(answerable_reviews)} "
        f"({summary['manual_review']['citations_fully_supported_percent']}%)"
    )
    if unanswerable_reviews:
        print(
            "Appropriate abstentions: "
            f"{abstention_quality['yes']}/{len(unanswerable_reviews)} "
            f"({summary['manual_review']['appropriate_abstention_percent']}%)"
        )
    print(f"Mean latency: {report.get('mean_latency_seconds')} seconds")
    print(f"Median latency: {report.get('median_latency_seconds')} seconds")
    print(f"\nSaved summary: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
