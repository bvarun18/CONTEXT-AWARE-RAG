
from pathlib import Path

from src.ingestion.vector_index import search_faiss_index


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "chunks_faiss.index"
METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunks_faiss_metadata.json"
)

EVALUATION_QUESTIONS = [
    {
        "query": "What is retrieval-augmented generation?",
        "relevant_file": "rag_basics.txt",
        "relevant_section": "RAG Basics",
    },
    {
        "query": "How does a vector index store document embeddings?",
        "relevant_file": "rag_basics.txt",
        "relevant_section": "Indexing Notes",
    },
    {
        "query": (
            "Why should retrieval quality be evaluated separately "
            "from answer quality?"
        ),
        "relevant_file": "rag_basics.txt",
        "relevant_section": "Testing Notes",
    },
    {
        "query": "What is the difference between dense retrieval and BM25?",
        "relevant_file": "rag_with_headings.pdf",
        "relevant_section": "4. Retrieval and Ranking",
    },
    {
        "query": "How does OCR extract text from scanned PDF documents?",
        "relevant_file": "rag_with_headings.pdf",
        "relevant_section": "6. OCR and Scanned Documents",
    },
]


def matches_expected_section(result, question):
    """Match by source document and section, not generated IDs."""
    if result.get("file_name") != question["relevant_file"]:
        return False

    expected_section = question["relevant_section"]

    if result.get("section_heading") == expected_section:
        return True

    section_headings = result.get("section_headings", [])

    return expected_section in section_headings


def main():
    if not INDEX_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Chunk index not found. Build the chunk FAISS index first."
        )

    hits_at_3 = 0
    reciprocal_ranks = []

    for question in EVALUATION_QUESTIONS:
        query = question["query"]

        results = search_faiss_index(
            query=query,
            index_path=str(INDEX_PATH),
            metadata_path=str(METADATA_PATH),
            top_k=3,
        )

        relevant_rank = next(
            (
                rank
                for rank, result in enumerate(results, start=1)
                if matches_expected_section(result, question)
            ),
            None,
        )

        if relevant_rank is not None:
            hits_at_3 += 1
            reciprocal_ranks.append(1.0 / relevant_rank)
        else:
            reciprocal_ranks.append(0.0)

        print("\n" + "-" * 70)
        print("Query:", query)
        print(
            "Expected:",
            question["relevant_file"],
            "|",
            question["relevant_section"],
        )

        for rank, result in enumerate(results, start=1):
            is_relevant = matches_expected_section(result, question)
            marker = " [RELEVANT]" if is_relevant else ""

            print(
                f"{rank}. {result.get('file_name')} | "
                f"{result.get('section_heading')} | "
                f"score={result.get('faiss_score', 0):.4f}"
                f"{marker}"
            )

        print("Relevant rank:", relevant_rank or "Not in top 3")

    total = len(EVALUATION_QUESTIONS)

    hit_rate_at_3 = hits_at_3 / total
    mean_reciprocal_rank = sum(reciprocal_ranks) / total

    print("\n" + "=" * 70)
    print("INITIAL RETRIEVAL EVALUATION")
    print(f"Questions: {total}")
    print(f"Hits@3: {hits_at_3}/{total}")
    print(f"Hit Rate@3: {hit_rate_at_3:.3f}")
    print(f"MRR@3: {mean_reciprocal_rank:.3f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
