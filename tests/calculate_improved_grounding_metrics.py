
"""Calculate claim-level grounding and citation metrics."""

import csv
import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "results"
    / "claim_grounding_improved.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "results"
    / "claim_grounding_improved_metrics.json"
)

VALID_LABELS = {
    "supported",
    "partially_supported",
    "unsupported",
    "not_applicable",
}

def percentage(numerator, denominator):
    if denominator == 0:
        return 0.0
    return round(numerator / denominator * 100, 2)


def calculate_metrics():
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(INPUT_PATH)

    with INPUT_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("The review CSV contains no claims.")

    for row in rows:
        for column in ("claim_support", "citation_support"):
            label = row.get(column, "").strip()

            if label not in VALID_LABELS:
                raise ValueError(
                    f"Invalid or pending {column} label "
                    f"for {row.get('question_id')}-"
                    f"{row.get('claim_number')}: {label}"
                )

    # Exclude non-factual statements such as the E05 abstention.
    factual_rows = [
        row for row in rows
        if row["claim_support"] != "not_applicable"
    ]

    claim_counts = Counter(
        row["claim_support"] for row in factual_rows
    )

    total_claims = len(factual_rows)
    supported = claim_counts["supported"]
    partial = claim_counts["partially_supported"]
    unsupported = claim_counts["unsupported"]

    # Citation coverage: factual claims with at least one citation.
    cited_rows = [
        row for row in factual_rows
        if row.get("citation_ids", "").strip()
    ]

    uncited_count = total_claims - len(cited_rows)

    # Citation support is assessed only for claims with citations.
    citation_counts = Counter(
        row["citation_support"] for row in cited_rows
    )

    total_cited = len(cited_rows)
    citation_supported = citation_counts["supported"]
    citation_partial = citation_counts["partially_supported"]
    citation_unsupported = citation_counts["unsupported"]

    metrics = {
        "evaluation": "Manual claim-level grounding evaluation",
        "input_file": str(INPUT_PATH),
        "total_review_rows": len(rows),
        "non_applicable_claims": sum(
            row["claim_support"] == "not_applicable"
            for row in rows
        ),
        "claim_metrics": {
            "total_applicable_claims": total_claims,
            "supported": supported,
            "partially_supported": partial,
            "unsupported": unsupported,
            "fully_supported_rate_percent": percentage(
                supported, total_claims
            ),
            "partially_supported_rate_percent": percentage(
                partial, total_claims
            ),
            "any_support_rate_percent": percentage(
                supported + partial, total_claims
            ),
            "unsupported_claim_rate_percent": percentage(
                unsupported, total_claims
            ),
        },
        "citation_metrics": {
            "claims_with_citations": total_cited,
            "claims_without_citations": uncited_count,
            "citation_coverage_percent": percentage(
                total_cited, total_claims
            ),
            "citation_assessed_claims": total_cited,
            "citation_supported": citation_supported,
            "citation_partially_supported": citation_partial,
            "citation_unsupported": citation_unsupported,
            "fully_supported_citation_rate_percent": percentage(
                citation_supported, total_cited
            ),
            "any_citation_support_rate_percent": percentage(
                citation_supported + citation_partial,
                total_cited,
            ),
        },
        "notes": [
            "Non-applicable claims are excluded from factual claim metrics.",
            "Citation support is calculated only for claims with citation IDs.",
            "Citation coverage measures whether factual claims have citations.",
            "Metrics reflect the manually assigned labels in the review CSV.",
        ],
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nCLAIM-LEVEL GROUNDING EVALUATION")
    print("=" * 45)

    print("\nClaim metrics")
    for key, value in metrics["claim_metrics"].items():
        print(f"{key}: {value}")

    print("\nCitation metrics")
    for key, value in metrics["citation_metrics"].items():
        print(f"{key}: {value}")

    print("\nResults saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    calculate_metrics()
