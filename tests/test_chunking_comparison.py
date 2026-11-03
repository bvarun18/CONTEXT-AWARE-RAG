
from pathlib import Path

from src.ingestion.vector_index import search_faiss_index


ROOT = Path(__file__).resolve().parents[1]

INDEXES = {
    "Fixed-size": {
        "index": ROOT / "data/processed/fixed_size_faiss.index",
        "metadata": ROOT / "data/processed/fixed_size_faiss_metadata.json",
    },
    "Dynamic": {
        "index": ROOT / "data/processed/chunks_faiss.index",
        "metadata": ROOT / "data/processed/chunks_faiss_metadata.json",
    },
}

# Evidence phrases are based on the content of the source documents.
# A result is relevant when its text contains at least one phrase
# associated with the expected answer.
QUESTIONS = [
    {
        "query": "What is retrieval-augmented generation?",
        "evidence_phrases": [
            "combines retrieval with language generation",
            "combines document retrieval with language generation",
        ],
    },
    {
        "query": "How does a vector index store document embeddings?",
        "evidence_phrases": [
            "vector index stores embeddings for similarity search",
            "FAISS indexes vectors and retrieves nearby candidates",
        ],
    },
    {
        "query": (
            "Why should retrieval quality be evaluated separately "
            "from answer quality?"
        ),
        "evidence_phrases": [
            "measure retrieval quality separately from answer quality",
            "measure retrieval quality separately",
        ],
    },
    {
        "query": "What is the difference between dense retrieval and BM25?",
        "evidence_phrases": [
            "BM25 is a lexical method based on term matching",
            "dense retrieval represents text as vectors",
            "dense retrieval captures semantic similarity",
        ],
    },
    {
        "query": "How does OCR extract text from scanned PDF documents?",
        "evidence_phrases": [
            "converts visible text into machine-readable text",
            "OCR should extract this sentence",
            "scanned pages require text recognition",
        ],
    },
]


def is_relevant(result, question):
    text = result.get("text", "").casefold()
    return any(
        phrase.casefold() in text
        for phrase in question["evidence_phrases"]
    )


def evaluate_method(method, paths):
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    hits = 0
    reciprocal_ranks = []

    print(f"\n{'=' * 75}")
    print(f"METHOD: {method}")
    print("=" * 75)

    for question in QUESTIONS:
        results = search_faiss_index(
            query=question["query"],
            index_path=str(paths["index"]),
            metadata_path=str(paths["metadata"]),
            top_k=3,
        )

        relevant_rank = next(
            (
                rank
                for rank, result in enumerate(results, start=1)
                if is_relevant(result, question)
            ),
            None,
        )

        if relevant_rank is None:
            reciprocal_ranks.append(0.0)
        else:
            hits += 1
            reciprocal_ranks.append(1.0 / relevant_rank)

        print(f"\nQuery: {question['query']}")

        for rank, result in enumerate(results, start=1):
            relevant = is_relevant(result, question)
            marker = " [RELEVANT EVIDENCE]" if relevant else ""

            print(
                f"{rank}. {result.get('file_name')} | "
                f"section={result.get('section_heading')} | "
                f"score={result.get('faiss_score', 0):.4f}"
                f"{marker}"
            )

            if relevant:
                print("   Evidence:", result.get("text", "")[:220])

        print("First relevant rank:", relevant_rank or "Not in top 3")

    total = len(QUESTIONS)
    hit_rate = hits / total
    mrr = sum(reciprocal_ranks) / total

    print(f"\n{method} summary")
    print(f"Hit Rate@3: {hit_rate:.3f} ({hits}/{total})")
    print(f"MRR@3: {mrr:.3f}")

    return {
        "hit_rate_at_3": hit_rate,
        "mrr_at_3": mrr,
    }


def main():
    summaries = {}

    for method, paths in INDEXES.items():
        summaries[method] = evaluate_method(method, paths)

    print(f"\n{'=' * 75}")
    print("FINAL COMPARISON")
    print("=" * 75)

    for method, metrics in summaries.items():
        print(
            f"{method:12} | "
            f"Hit Rate@3: {metrics['hit_rate_at_3']:.3f} | "
            f"MRR@3: {metrics['mrr_at_3']:.3f}"
        )


if __name__ == "__main__":
    main()
