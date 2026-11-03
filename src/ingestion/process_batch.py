
import argparse
from pathlib import Path

from src.ingestion.record_builder import build_document_records
from src.ingestion.record_storage import save_records_jsonl


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".html", ".htm", ".txt"}


def process_batch(
    input_dir: str | Path,
    output_file: str | Path,
) -> tuple[int, int, list[str]]:
    """Process supported documents in a directory.

    Returns:
        Number of documents processed, number of records created,
        and a list of error messages.
    """
    input_path = Path(input_dir)

    if not input_path.is_dir():
        raise NotADirectoryError(
            f"Input directory does not exist: {input_path}"
        )

    all_records = []
    processed_documents = 0
    errors = []

    files = sorted(
        path
        for path in input_path.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for file_path in files:
        try:
            records = build_document_records(file_path)
            all_records.extend(records)
            processed_documents += 1

            print(
                f"[OK] {file_path.name}: "
                f"{len(records)} records"
            )

        except Exception as error:
            message = f"{file_path.name}: {error}"
            errors.append(message)
            print(f"[ERROR] {message}")

    saved_path = save_records_jsonl(all_records, output_file)

    print("\nBatch processing complete.")
    print(f"Documents processed: {processed_documents}")
    print(f"Records created: {len(all_records)}")
    print(f"Documents with errors: {len(errors)}")
    print(f"Output: {saved_path.resolve()}")

    return processed_documents, len(all_records), errors


def main():
    parser = argparse.ArgumentParser(
        description="Batch-process supported documents."
    )
    parser.add_argument(
        "--input",
        default="data/raw",
        help="Directory containing source documents.",
    )
    parser.add_argument(
        "--output",
        default="data/processed/records.jsonl",
        help="Output JSONL file.",
    )
    args = parser.parse_args()

    process_batch(args.input, args.output)


if __name__ == "__main__":
    main()
