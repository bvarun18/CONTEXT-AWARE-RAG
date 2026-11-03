
"""Build a manual claim-level citation grounding review dataset."""

import csv
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "results"
    / "end_to_end_evaluation.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "results"
    / "claim_grounding_review.csv"
)


def extract_citation_ids(text):
    """Extract numeric citations such as [1] and [1, 2]."""
    found = set()

    groups = re.findall(r"\[((?:\s*\d+\s*,?)+)\]", text)

    for group in groups:
        found.update(
            int(value)
            for value in re.findall(r"\d+", group)
        )

    return sorted(found)


def split_into_claims(answer):
    """Split an answer into reviewable sentences or list items."""
    claims = []

    for line in answer.splitlines():
        line = line.strip()

        if not line:
            continue

        # Remove common Markdown list prefixes.
        line = re.sub(r"^[-*]\s+", "", line)
        line = re.sub(r"^\d+[.)]\s+", "", line)

        # Split sentences while retaining their citations.
        parts = re.split(
            r"(?<=[.!?])\s+(?=[A-Z0-9])",
            line,
        )

        for part in parts:
            part = part.strip()

            if part:
                claims.append(part)

    return claims


def build_review():
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(
            f"Evaluation report not found: {INPUT_PATH}"
        )

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        report = json.load(file)

    rows = []

    for result in report.get("results", []):
        if "error" in result:
            continue

        answer = result.get("answer", "")
        sources = result.get("sources", [])

        source_lookup = {
            source["citation_id"]: source
            for source in sources
            if "citation_id" in source
        }

        claims = split_into_claims(answer)

        for claim_number, claim in enumerate(claims, start=1):
            citation_ids = extract_citation_ids(claim)

            cited_evidence = []

            for citation_id in citation_ids:
                source = source_lookup.get(citation_id)

                if source:
                    cited_evidence.append(
                        f"[{citation_id}] "
                        f"File: {source.get('file_name', '')} | "
                        f"Sections: {', '.join(source.get('sections', []))} | "
                        f"Evidence: {source.get('text', '')}"
                    )
                else:
                    cited_evidence.append(
                        f"[{citation_id}] SOURCE NOT FOUND"
                    )

            rows.append({
                "question_id": result.get("id", ""),
                "question": result.get("question", ""),
                "answerable": result.get("answerable", ""),
                "claim_number": claim_number,
                "claim": claim,
                "citation_ids": ", ".join(
                    str(value) for value in citation_ids
                ),
                "cited_evidence": "\n\n".join(cited_evidence),
                "claim_support": "pending",
                "citation_support": "pending",
                "review_notes": "",
            })

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "question_id",
        "question",
        "answerable",
        "claim_number",
        "claim",
        "citation_ids",
        "cited_evidence",
        "claim_support",
        "citation_support",
        "review_notes",
    ]

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 55)
    print("CLAIM-LEVEL GROUNDING REVIEW DATASET")
    print("=" * 55)
    print("Questions processed:", len(report.get("results", [])))
    print("Claims extracted:", len(rows))
    print("Output file:", OUTPUT_PATH)
    print("\nReview labels:")
    print("supported")
    print("partially_supported")
    print("unsupported")
    print("not_applicable")


if __name__ == "__main__":
    build_review()
