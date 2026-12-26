
import csv
import json
import statistics
from pathlib import Path

BASE = Path("data/evaluation/results")

VERSIONS = {
    "v2": BASE / "answer_quality_context_expansion_verifier_v2",
    "v3": BASE / "answer_quality_context_expansion_verifier_v3",
}

CONDITIONS = {
    "baseline_no_expansion": "baseline",
    "filtered_adjacent_expansion": "expansion",
}

RATINGS = ["Correct", "Partially Correct", "Incorrect"]


def read_review(version_folder):
    path = version_folder / "manual_correctness_review_validated.csv"

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        return {
            row["question_id"]: row
            for row in csv.DictReader(file)
        }


def read_experiment(version_folder):
    path = version_folder / "answer_quality_experiment.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return data


def get_latency(records, condition):
    values = [
        record["latency_ms"] / 1000
        for record in records
        if record.get("condition") == condition
        and record.get("status") == "completed"
        and isinstance(record.get("latency_ms"), (int, float))
    ]

    return {
        "mean": statistics.mean(values) if values else 0,
        "median": statistics.median(values) if values else 0,
        "count": len(values),
    }


def get_manual_counts(review, rating_column):
    counts = {rating: 0 for rating in RATINGS}

    for row in review.values():
        rating = row.get(rating_column, "").strip()

        if rating not in counts:
            raise ValueError(
                f"Invalid or missing rating: {rating!r}"
            )

        counts[rating] += 1

    total = len(review)

    return {
        **counts,
        "total": total,
        "correct_rate": counts["Correct"] / total if total else 0,
        "partial_rate": counts["Partially Correct"] / total if total else 0,
        "incorrect_rate": counts["Incorrect"] / total if total else 0,
    }


all_data = {}

for version, folder in VERSIONS.items():
    review = read_review(folder)
    experiment = read_experiment(folder)

    all_data[version] = {
        "review": review,
        "experiment": experiment,
    }

# Ensure both versions use the same question IDs.
v2_ids = set(all_data["v2"]["review"])
v3_ids = set(all_data["v3"]["review"])

if v2_ids != v3_ids:
    raise ValueError(
        f"Question IDs differ. "
        f"Only v2: {sorted(v2_ids - v3_ids)}; "
        f"Only v3: {sorted(v3_ids - v2_ids)}"
    )

summary_rows = []

print("\n" + "=" * 75)
print("V2 vs V3 — ANSWER QUALITY COMPARISON")
print("=" * 75)

for condition, label in CONDITIONS.items():
    print(f"\n{label.upper()}")

    for version in ("v2", "v3"):
        item = all_data[version]
        review = item["review"]
        experiment = item["experiment"]

        rating_column = f"{label}_correctness_review"
        citation_column = f"{label}_citation_verified"

        manual = get_manual_counts(review, rating_column)

        metrics = experiment["summary"][condition]

        records = item["experiment"]["results"]
        latency = get_latency(records, condition)

        row = {
            "version": version,
            "condition": label,
            **manual,
            "answerable_verification_rate":
                metrics["answerable_verification_rate"],
            "unanswerable_abstention_accuracy":
                metrics["unanswerable_abstention_accuracy"],
            "mean_latency_seconds": latency["mean"],
            "median_latency_seconds": latency["median"],
            "mean_evidence_words": metrics["mean_evidence_words"],
        }

        summary_rows.append(row)

        print(f"\n{version.upper()}:")
        print(
            f"  Correct: {manual['Correct']}/{manual['total']} "
            f"({manual['correct_rate']:.2%})"
        )
        print(f"  Partially correct: {manual['Partially Correct']}")
        print(f"  Incorrect: {manual['Incorrect']}")
        print(
            "  Answerable verification: "
            f"{metrics['answerable_verification_rate']:.2%}"
        )
        print(
            "  Unanswerable abstention: "
            f"{metrics['unanswerable_abstention_accuracy']:.2%}"
        )
        print(f"  Mean latency: {latency['mean']:.2f}s")
        print(f"  Median latency: {latency['median']:.2f}s")
        print(
            f"  Mean evidence words: "
            f"{metrics['mean_evidence_words']:.2f}"
        )

# Question-by-question manual outcome changes.
change_rows = []

for question_id in sorted(v2_ids, key=lambda q: int(q[1:])):
    row = {"question_id": question_id}

    for label in ("baseline", "expansion"):
        v2_rating = all_data["v2"]["review"][question_id][
            f"{label}_correctness_review"
        ].strip()

        v3_rating = all_data["v3"]["review"][question_id][
            f"{label}_correctness_review"
        ].strip()

        row[f"{label}_v2"] = v2_rating
        row[f"{label}_v3"] = v3_rating
        row[f"{label}_changed"] = v2_rating != v3_rating

    change_rows.append(row)

# Save outputs separately; original experiment files remain unchanged.
output_folder = BASE / "answer_quality_v2_v3_comparison"
output_folder.mkdir(parents=True, exist_ok=True)

summary_path = output_folder / "comparison_summary.csv"
changes_path = output_folder / "question_level_changes.csv"
report_path = output_folder / "comparison_report.txt"


summary_fields = list(summary_rows[0].keys())

with summary_path.open(
    "w", encoding="utf-8-sig", newline=""
) as file:
    writer = csv.DictWriter(file, fieldnames=summary_fields)
    writer.writeheader()
    writer.writerows(summary_rows)

with changes_path.open(
    "w", encoding="utf-8-sig", newline=""
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(change_rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(change_rows)

changed_baseline = sum(
    row["baseline_changed"] for row in change_rows
)

changed_expansion = sum(
    row["expansion_changed"] for row in change_rows
)

with report_path.open("w", encoding="utf-8") as file:
    file.write("V2 vs V3 ANSWER QUALITY COMPARISON\n")
    file.write("=" * 50 + "\n\n")

    for row in summary_rows:
        file.write(
            f"{row['version'].upper()} - "
            f"{row['condition'].upper()}\n"
        )

        for key, value in row.items():
            if key not in ("version", "condition"):
                file.write(f"{key}: {value}\n")

        file.write("\n")

    file.write(
        f"Baseline rating changes: {changed_baseline}/14\n"
    )
    file.write(
        f"Expansion rating changes: {changed_expansion}/14\n"
    )

print("\n" + "=" * 75)
print("QUESTION-LEVEL COMPARISON")
print("=" * 75)
print(f"Baseline ratings changed: {changed_baseline}/14")
print(f"Expansion ratings changed: {changed_expansion}/14")

print("\nFiles created:")
print(summary_path)
print(changes_path)
print(report_path)
