
import argparse
from pathlib import Path

from src.ingestion.record_builder import build_document_records
from src.ingestion.record_storage import save_records_jsonl


def main():
    parser = argparse.ArgumentParser(
        description="Extract and save structured document records."
    )
    parser.add_argument(
        "file",
        help="Path to a PDF, DOCX, HTML, or TXT document.",
    )
    parser.add_argument(
        "--output",
        default="data/processed/records.jsonl",
        help="Output JSONL file path.",
    )
    args = parser.parse_args()

    input_path = Path(args.file)

    records = build_document_records(input_path)
    output_path = save_records_jsonl(records, args.output)

    print(f"Input document: {input_path}")
    print(f"Records created: {len(records)}")
    print(f"Output saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
