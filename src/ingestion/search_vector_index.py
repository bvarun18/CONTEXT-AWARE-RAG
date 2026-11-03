
import argparse

from src.ingestion.vector_index import search_faiss_index


def main():
    parser = argparse.ArgumentParser(
        description="Search document records using FAISS."
    )
    parser.add_argument(
        "query",
        help="Natural-language search query.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of results to return.",
    )
    args = parser.parse_args()

    results = search_faiss_index(
        query=args.query,
        index_path="data/processed/faiss.index",
        metadata_path="data/processed/faiss_metadata.json",
        top_k=args.top_k,
    )

    if not results:
        print("No results found.")
        return

    for rank, result in enumerate(results, start=1):
        print(f"\nResult {rank}")
        print(f"Document: {result['file_name']}")
        print(f"Similarity score: {result['faiss_score']:.4f}")
        print(f"Text: {result['text']}")


if __name__ == "__main__":
    main()
