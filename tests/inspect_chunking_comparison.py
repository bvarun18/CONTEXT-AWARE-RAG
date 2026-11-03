
from pathlib import Path

from src.ingestion.vector_index import search_faiss_index


ROOT = Path(__file__).resolve().parents[1]

FIXED_INDEX = ROOT / "data/processed/fixed_size_faiss.index"
FIXED_METADATA = (
    ROOT / "data/processed/fixed_size_faiss_metadata.json"
)

QUESTIONS = [
    "What is retrieval-augmented generation?",
    "How does a vector index store document embeddings?",
    "Why should retrieval quality be evaluated separately from answer quality?",
    "What is the difference between dense retrieval and BM25?",
    "How does OCR extract text from scanned PDF documents?",
]


def main():
    for query in QUESTIONS:
        print("\n" + "=" * 80)
        print("QUERY:", query)

        results = search_faiss_index(
            query=query,
            index_path=str(FIXED_INDEX),
            metadata_path=str(FIXED_METADATA),
            top_k=3,
        )

        for rank, result in enumerate(results, start=1):
            print(
                f"\n{rank}. {result.get('file_name')} | "
                f"score={result.get('faiss_score', 0):.4f}"
            )
            print("Sections:", result.get("section_headings", []))
            print("Text:", result.get("text", ""))


if __name__ == "__main__":
    main()
