
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from src.ingestion.vector_index import search_faiss_index

ROOT = Path(__file__).resolve().parents[1]

QUESTIONS_PATH = ROOT / "data/processed/evaluation_questions.json"
INDEX_PATH = ROOT / "data/processed/chunks_faiss.index"
METADATA_PATH = ROOT / "data/processed/chunks_faiss_metadata.json"

CANDIDATE_K = 10
FINAL_K = 3


def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"[a-z0-9]+", text.casefold())


def normalize(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def is_relevant(result, question):
    """Match the predefined evidence phrases against original chunk text."""
    text = normalize(result.get("text", ""))

    return any(
        normalize(phrase) in text
        for phrase in question["evidence_phrases"]
    )



def rerank_candidates(query, candidates):
    """
    Rerank dense-retrieval candidates using BM25, query-term coverage,
    and dense similarity as tie-breakers.
    """
    if not candidates:
        return []

    documents = [
        tokenize(
            candidate.get("context_text")
            or candidate.get("text", "")
        )
        for candidate in candidates
    ]

    query_tokens = tokenize(query)

    if not query_tokens:
        return [
            {
                **candidate,
                "bm25_score": 0.0,
                "query_term_coverage": 0.0,
                "original_dense_rank": rank,
            }
            for rank, candidate in enumerate(candidates, start=1)
        ]

    # BM25 can produce unintuitive scores with very small candidate pools.
    # Query-term coverage provides an additional lexical relevance signal.
    bm25 = BM25Okapi(documents)
    lexical_scores = bm25.get_scores(query_tokens)
    unique_query_tokens = set(query_tokens)

    scored = []

    for original_rank, (candidate, lexical_score, document_tokens) in enumerate(
        zip(candidates, lexical_scores, documents),
        start=1,
    ):
        document_terms = set(document_tokens)
        coverage = (
            len(unique_query_tokens & document_terms)
            / len(unique_query_tokens)
        )

        scored.append(
            (
                coverage,
                float(lexical_score),
                float(candidate.get("faiss_score", 0.0)),
                original_rank,
                candidate,
            )
        )

    scored.sort(
        key=lambda item: (
            -item[0],
            -item[1],
            -item[2],
            item[3],
        )
    )

    return [
        {
            **candidate,
            "bm25_score": lexical_score,
            "query_term_coverage": coverage,
            "original_dense_rank": original_rank,
        }
        for coverage, lexical_score, _, original_rank, candidate in scored
    ]



def evaluate(questions):
    dense_hits = 0
    reranked_hits = 0
    dense_rr = []
    reranked_rr = []

    for question in questions:
        candidates = search_faiss_index(
            query=question["query"],
            index_path=str(INDEX_PATH),
            metadata_path=str(METADATA_PATH),
            top_k=CANDIDATE_K,
        )

        dense_rank = next(
            (
                rank
                for rank, result in enumerate(candidates, start=1)
                if is_relevant(result, question)
            ),
            None,
        )

        reranked = rerank_candidates(
            question["query"],
            candidates,
        )

        final_results = reranked[:FINAL_K]

        reranked_rank = next(
            (
                rank
                for rank, result in enumerate(final_results, start=1)
                if is_relevant(result, question)
            ),
            None,
        )

        if dense_rank is not None and dense_rank <= FINAL_K:
            dense_hits += 1

        if reranked_rank is not None:
            reranked_hits += 1

        dense_rr.append(
            1.0 / dense_rank
            if dense_rank is not None and dense_rank <= FINAL_K
            else 0.0
        )

        reranked_rr.append(
            1.0 / reranked_rank
            if reranked_rank is not None
            else 0.0
        )

        print(
            f"{question['id']} | "
            f"dense_rank={dense_rank or 'not in top 10'} | "
            f"reranked_rank={reranked_rank or 'not in top 3'}"
        )

    total = len(questions)

    print("\n=== DENSE TOP-3 BASELINE ===")
    print(f"Hit Rate@3: {dense_hits / total:.3f} ({dense_hits}/{total})")
    print(f"MRR@3: {sum(dense_rr) / total:.3f}")

    print("\n=== BM25 RERANKED TOP-3 ===")
    print(
        f"Hit Rate@3: {reranked_hits / total:.3f} "
        f"({reranked_hits}/{total})"
    )
    print(f"MRR@3: {sum(reranked_rr) / total:.3f}")


def main():
    if not INDEX_PATH.is_file() or not METADATA_PATH.is_file():
        raise FileNotFoundError(
            "Dynamic FAISS index or metadata is missing."
        )

    with QUESTIONS_PATH.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    if not questions:
        raise ValueError("Evaluation question set is empty.")

    print(f"Questions: {len(questions)}")
    print(f"Candidate pool: top {CANDIDATE_K}")
    print(f"Final results: top {FINAL_K}\n")

    evaluate(questions)


if __name__ == "__main__":
    main()
