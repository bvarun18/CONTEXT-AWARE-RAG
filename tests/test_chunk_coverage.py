
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "Original records": ROOT / "data/processed/records.jsonl",
    "Fixed-size chunks": ROOT / "data/processed/fixed_size_chunks.jsonl",
    "Dynamic chunks": ROOT / "data/processed/chunks.jsonl",
}

TOKEN_PATTERN = re.compile(r"\b\w+\b", re.UNICODE)


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def document_key(record):
    return (
        record.get("file_name")
        or record.get("source_path")
        or record.get("document_id")
        or "unknown_document"
    )


def tokenize(text):
    return TOKEN_PATTERN.findall(text.casefold())


def document_token_counts(records):
    grouped = defaultdict(Counter)

    for record in records:
        tokens = tokenize(
    record.get("context_text") or record.get("text", "")
)
        grouped[document_key(record)].update(tokens)

    return grouped


def coverage_report(original_records, chunk_records, label):
    originals = document_token_counts(original_records)
    chunks = document_token_counts(chunk_records)

    original_total = 0
    covered_total = 0
    missing_by_document = {}

    for doc_key, original_counts in originals.items():
        chunk_counts = chunks.get(doc_key, Counter())

        document_total = sum(original_counts.values())
        document_covered = sum(
            min(count, chunk_counts[token])
            for token, count in original_counts.items()
        )

        original_total += document_total
        covered_total += document_covered

        missing_tokens = []
        for token, count in original_counts.items():
            missing_count = count - min(count, chunk_counts[token])
            if missing_count:
                missing_tokens.extend([token] * missing_count)

        if missing_tokens:
            missing_by_document[doc_key] = missing_tokens

    coverage = (
        covered_total / original_total
        if original_total
        else 0.0
    )

    print(f"\n{label}")
    print("-" * 60)
    print(f"Original text tokens: {original_total}")
    print(f"Tokens represented in chunks: {covered_total}")
    print(f"Tokens not accounted for: {original_total - covered_total}")
    print(f"Token coverage: {coverage:.2%}")

    if missing_by_document:
        print("Documents with unaccounted-for tokens:")
        for doc_key, tokens in missing_by_document.items():
            preview = ", ".join(tokens[:20])
            print(f"  {doc_key}: {len(tokens)} token(s)")
            print(f"    Examples: {preview}")
    else:
        print("All original token counts are represented.")

    return coverage


def main():
    for path in FILES.values():
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    original_records = load_jsonl(FILES["Original records"])
    fixed_records = load_jsonl(FILES["Fixed-size chunks"])
    dynamic_records = load_jsonl(FILES["Dynamic chunks"])

    print(f"Original records: {len(original_records)}")
    print(f"Fixed-size chunks: {len(fixed_records)}")
    print(f"Dynamic chunks: {len(dynamic_records)}")

    coverage_report(
        original_records,
        fixed_records,
        "FIXED-SIZE TOKEN COVERAGE",
    )
    coverage_report(
        original_records,
        dynamic_records,
        "DYNAMIC TOKEN COVERAGE",
    )


if __name__ == "__main__":
    main()
