
import json
from pathlib import Path

from tests.evaluate_end_to_end import citation_ids, malformed_citations


RESULTS_DIR = Path("data/evaluation/results")

EXPERIMENTS = {
    "Baseline": RESULTS_DIR / "end_to_end_baseline.json",
    "Experiment 1": RESULTS_DIR / "end_to_end_improved.json",
    "Experiment 2": RESULTS_DIR / "end_to_end_exp2.json",
}


def get_source_ids(sources):
    """Return citation IDs available in the retrieved sources."""
    source_ids = set()

    for source in sources:
        value = source.get("citation_id")

        if value is None:
            value = source.get("id")

        if value is None:
            value = source.get("source_id")

        if value is not None:
            try:
                source_ids.add(int(value))
            except (TypeError, ValueError):
                continue

    return source_ids


def analyze_experiment(name, file_path):
    """Analyze citation formatting and source-ID validity in one report."""
    if not file_path.exists():
        print(f"\n{name}: FILE NOT FOUND - {file_path}")
        return None

    with file_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    results = report.get("results", [])

    if not isinstance(results, list):
        print(f"\n{name}: Unexpected report format. 'results' is not a list.")
        return None

    total_answers = len(results)
    answers_with_malformed = 0
    total_malformed = 0
    answers_with_invalid_ids = 0
    total_citation_ids = 0
    total_invalid_ids = 0

    print(f"\n{'=' * 60}")
    print(name)
    print(f"Report: {file_path}")
    print(f"{'=' * 60}")

    for record in results:
        question_id = record.get("question_id", "Unknown")
        answer = record.get("answer", "")
        sources = record.get("sources", [])

        if not isinstance(sources, list):
            sources = []

        found_malformed = malformed_citations(answer)
        found_ids = citation_ids(answer)
        available_ids = get_source_ids(sources)

        invalid_ids = [
            citation_id
            for citation_id in found_ids
            if citation_id not in available_ids
        ]

        total_malformed += len(found_malformed)
        total_citation_ids += len(found_ids)
        total_invalid_ids += len(invalid_ids)

        if found_malformed:
            answers_with_malformed += 1

        if invalid_ids:
            answers_with_invalid_ids += 1

        print(f"\nQuestion: {question_id}")
        print(f"  Citation IDs in answer: {found_ids}")
        print(f"  Available source IDs: {sorted(available_ids)}")
        print(f"  Malformed citations: {found_malformed}")
        print(f"  Invalid source IDs: {invalid_ids}")

    summary = {
        "experiment": name,
        "report": str(file_path),
        "total_answers": total_answers,
        "answers_with_malformed_citations": answers_with_malformed,
        "total_malformed_citations": total_malformed,
        "answers_with_invalid_source_ids": answers_with_invalid_ids,
        "total_citation_ids": total_citation_ids,
        "total_invalid_source_ids": total_invalid_ids,
    }

    print(f"\n--- {name} summary ---")
    print(f"Answers analyzed: {total_answers}")
    print(
        "Answers with malformed citations: "
        f"{answers_with_malformed}"
    )
    print(f"Total malformed citations: {total_malformed}")
    print(
        "Answers with invalid source IDs: "
        f"{answers_with_invalid_ids}"
    )
    print(f"Total citation IDs checked: {total_citation_ids}")
    print(f"Total invalid source IDs: {total_invalid_ids}")

    return summary


def main():
    summaries = []

    for name, file_path in EXPERIMENTS.items():
        summary = analyze_experiment(name, file_path)

        if summary is not None:
            summaries.append(summary)

    output_path = RESULTS_DIR / "saved_citation_analysis.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(summaries, file, indent=4)

    print("\n" + "=" * 60)
    print("FINAL COMPARISON")
    print("=" * 60)

    for summary in summaries:
        print(
            f"{summary['experiment']}: "
            f"{summary['total_malformed_citations']} malformed, "
            f"{summary['total_invalid_source_ids']} invalid source IDs"
        )

    print(f"\nAnalysis saved to: {output_path}")


if __name__ == "__main__":
    main()
