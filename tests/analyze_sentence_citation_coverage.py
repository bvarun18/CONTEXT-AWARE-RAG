
import json
import re
from pathlib import Path


RESULTS_DIR = Path("data/evaluation/results")

EXPERIMENTS = {
    "Baseline": RESULTS_DIR / "end_to_end_baseline.json",
    "Experiment 1": RESULTS_DIR / "end_to_end_improved.json",
    "Experiment 2": RESULTS_DIR / "end_to_end_exp2.json",
}

# Supported citation formats: [1], [2, 3], [1, 2, 3]
CITATION_PATTERN = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")


def split_sentences(answer):
    """Split an answer into approximate sentences."""
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", answer.strip())
        if sentence.strip()
    ]


def analyze_experiment(name, file_path):
    """Calculate sentence-level citation coverage for one experiment."""
    if not file_path.exists():
        print(f"\n{name}: Report not found: {file_path}")
        return None

    with file_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    results = report.get("results", [])

    total_sentences = 0
    cited_sentences = 0
    uncited_sentences = 0

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    for record in results:
        # Exclude unanswerable questions from citation coverage.
        if not record.get("answerable", False):
            continue

        question_id = record.get("id", "Unknown")
        answer = record.get("answer", "")

        sentences = split_sentences(answer)

        question_cited = 0
        question_uncited = 0

        for sentence in sentences:
            total_sentences += 1

            if CITATION_PATTERN.search(sentence):
                cited_sentences += 1
                question_cited += 1
            else:
                uncited_sentences += 1
                question_uncited += 1

        print(f"\nQuestion: {question_id}")
        print(f"  Total sentences: {len(sentences)}")
        print(f"  Sentences with citations: {question_cited}")
        print(f"  Sentences without citations: {question_uncited}")

    coverage = (
        cited_sentences / total_sentences * 100
        if total_sentences
        else 0
    )

    summary = {
        "experiment": name,
        "answerable_questions": sum(
            1 for record in results if record.get("answerable", False)
        ),
        "total_sentences": total_sentences,
        "sentences_with_citations": cited_sentences,
        "sentences_without_citations": uncited_sentences,
        "sentence_citation_coverage_percent": round(coverage, 2),
    }

    print(f"\n--- {name} summary ---")
    print(f"Total sentences: {total_sentences}")
    print(f"Sentences with citations: {cited_sentences}")
    print(f"Sentences without citations: {uncited_sentences}")
    print(f"Sentence citation coverage: {coverage:.2f}%")

    return summary


def main():
    summaries = []

    for name, file_path in EXPERIMENTS.items():
        summary = analyze_experiment(name, file_path)

        if summary is not None:
            summaries.append(summary)

    output_path = RESULTS_DIR / "sentence_citation_coverage.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(summaries, file, indent=4)

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPARISON")
    print("=" * 60)

    for summary in summaries:
        print(
            f"{summary['experiment']}: "
            f"{summary['sentence_citation_coverage_percent']}% "
            f"({summary['sentences_with_citations']}/"
            f"{summary['total_sentences']} sentences)"
        )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
