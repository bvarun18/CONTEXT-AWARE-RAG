
import argparse

from src.ingestion.vector_index import build_faiss_index


def main():
    parser = argparse.ArgumentParser(
        description="Build a FAISS index from JSONL document records."
    )
    parser.add_argument(
        "--records",
        default="data/processed/records.jsonl",
        help="Input JSONL records file.",
    )
    parser.add_argument(
        "--index",
        default="data/processed/faiss.index",
        help="Output FAISS index file.",
    )
    parser.add_argument(
        "--metadata",
        default="data/processed/faiss_metadata.json",
        help="Output metadata file.",
    )
    args = parser.parse_args()

    build_faiss_index(
        records_path=args.records,
        index_path=args.index,
        metadata_path=args.metadata,
    )


if __name__ == "__main__":
    main()
