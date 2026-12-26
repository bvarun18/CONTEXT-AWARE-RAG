
import csv
from pathlib import Path

folder = Path(
    "data/evaluation/results/"
    "answer_quality_context_expansion_verifier_v3"
)

input_path = folder / "manual_correctness_review.csv"
output_path = folder / "manual_correctness_review_validated.csv"

# Proposed ratings based on our answer review
ratings = {
    "Q01": ("Correct", "Correct"),
    "Q02": ("Incorrect", "Correct"),
    "Q03": ("Correct", "Partially Correct"),
    "Q04": ("Incorrect", "Incorrect"),
    "Q06": ("Correct", "Correct"),
    "Q07": ("Correct", "Incorrect"),
    "Q08": ("Correct", "Correct"),
    "Q09": ("Incorrect", "Incorrect"),
    "Q10": ("Partially Correct", "Partially Correct"),
    "Q11": ("Partially Correct", "Incorrect"),
    "Q12": ("Correct", "Correct"),
    "Q13": ("Partially Correct", "Partially Correct"),
    "Q14": ("Partially Correct", "Incorrect"),
    "Q15": ("Partially Correct", "Partially Correct"),
}

with input_path.open(
    "r", encoding="utf-8-sig", newline=""
) as file:
    reader = csv.DictReader(file)
    rows = list(reader)
    fieldnames = reader.fieldnames

required_columns = {
    "question_id",
    "baseline_correctness_review",
    "expansion_correctness_review",
}

if not fieldnames or not required_columns.issubset(fieldnames):
    raise ValueError(
        "CSV headers are missing or incorrect. "
        f"Found: {fieldnames}"
    )

if len(rows) != 14:
    raise ValueError(
        f"Expected 14 questions, found {len(rows)}"
    )

found_ids = {row["question_id"] for row in rows}

if found_ids != set(ratings):
    raise ValueError(
        f"Question IDs do not match. Found: {sorted(found_ids)}"
    )

for row in rows:
    baseline, expansion = ratings[row["question_id"]]

    row["baseline_correctness_review"] = baseline
    row["expansion_correctness_review"] = expansion

with output_path.open(
    "w", encoding="utf-8-sig", newline=""
) as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print("V3 manual ratings applied successfully.")
print("Questions reviewed:", len(rows))
print("Output:", output_path)

for condition, column in [
    ("Baseline", "baseline_correctness_review"),
    ("Expansion", "expansion_correctness_review"),
]:
    counts = {
        rating: sum(row[column] == rating for row in rows)
        for rating in ("Correct", "Partially Correct", "Incorrect")
    }
    print(f"\n{condition}:")
    for rating, count in counts.items():
        print(f"  {rating}: {count}")
