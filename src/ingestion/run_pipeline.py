
import argparse
from pathlib import Path

from src.ingestion.process_batch import process_batch
from src.ingestion.vector_index import build_faiss_index


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Process source documents and build a FAISS index."
        )
    )
    parser.add_argument(
        "--input",
        default="data/raw",
        help="Directory containing source documents.",
    )
    parser.add_argument(
        "--records",
        default="data/processed/records.jsonl",
        help="Output JSONL records file.",
    )
    parser.add_argument(
        "--index",
        default="data/processed/faiss.index",
        help="Output FAISS index file.",
    )
    parser.add_argument(
        "--metadata",
        default="data/processed/faiss_metadata.json",
        help="Output FAISS metadata file.",
    )
    args = parser.parse_args()

    processed, record_count, errors = process_batch(
        input_dir=args.input,
        output_file=args.records,
    )

    if errors:
        raise SystemExit(
            f"Batch processing encountered {len(errors)} error(s). "
            "Review the messages above before building the index."
        )

    if processed == 0 or record_count == 0:
        raise SystemExit(
            "No document records were created. "
            "Add supported documents before building the index."
        )

    indexed_count = build_faiss_index(
        records_path=args.records,
        index_path=args.index,
        metadata_path=args.metadata,
    )

    print("\nPipeline completed successfully.")
    print(f"Documents processed: {processed}")
    print(f"Records created: {record_count}")
    print(f"Records indexed: {indexed_count}")


if __name__ == "__main__":
    main()
