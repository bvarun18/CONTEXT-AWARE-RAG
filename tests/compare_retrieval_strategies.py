
"""Compare FAISS-only retrieval against hybrid FAISS + BM25 retrieval."""

import json
import statistics
import time
from pathlib import Path

from src.retrieval.retriever import retrieve
from src.ingestion.vector_index import search_faiss_index

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "chunks_faiss.index"
METADATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "chunks_faiss_metadata.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "results"
    / "retrieval_strategy_comparison.json"
)

TOP_K = 3

EVALUATION_QUESTIONS = [
    # RAG basics
    {
        "query": "What is retrieval-augmented generation?",
        "relevant_file": "rag_basics.txt",
        "relevant_section": "RAG Basics",
    },
    {
        "query": "How does RAG use retrieved information to answer questions?",
        "relevant_file": "rag_basics.txt",
        "relevant_section": "RAG Basics",
    },
    {
        "query": "What role does external knowledge play in RAG?",
        "relevant_file": "rag_basics.txt",
        "relevant_section": "RAG Basics",
    },

    # Embeddings and indexing
    {
        "query": "How does a vector index store document embeddings?",
        "relevant_file": "rag_basics.txt",
        "relevant_section": "Indexing Notes",
    },
    {
        "query": "What are embeddings used for in document retrieval?",
        "relevant_file": "rag_project_notes.docx",
        "relevant_section": "Embeddings and FAISS",
    },
    {
        "query": "What is the purpose of FAISS in a retrieval system?",
        "relevant_file": "rag_project_notes.docx",
        "relevant_section": "Embeddings and FAISS",
    },

    # Ingestion
    {
        "query": "What are the main stages of a document ingestion pipeline?",
        "relevant_file": "rag_project_notes.docx",
        "relevant_section": "Ingestion Pipeline",
    },
    {
        "query": "How are documents prepared before retrieval?",
        "relevant_file": "rag_project_notes.docx",
        "relevant_section": "Ingestion Pipeline",
    },
    {
        "query": "Why is document preprocessing important in RAG?",
        "relevant_file": "rag_project_notes.docx",
        "relevant_section": "Ingestion Pipeline",
    },

    # Dense retrieval and BM25
    {
        "query": "What is dense retrieval?",
        "relevant_file": "rag_retrieval_notes.html",
        "relevant_section": "Dense Retrieval",
    },
    {
        "query": "How does lexical retrieval match a query with documents?",
        "relevant_file": "rag_retrieval_notes.html",
        "relevant_section": "Lexical Retrieval",
    },
    {
        "query": "What is the difference between dense retrieval and BM25?",
        "relevant_file": "rag_with_headings.pdf",
        "relevant_section": "4. Retrieval and Ranking",
    },
    {
        "query": "How can dense and lexical retrieval be combined?",
        "relevant_file": "rag_project_notes.docx",
        "relevant_section": "Hybrid Retrieval",
    },
    {
        "query": "What is hybrid retrieval intended to improve?",
        "relevant_file": "rag_project_notes.docx",
        "relevant_section": "Hybrid Retrieval",
    },

    # Document structure and chunking
    {
        "query": "Why does document structure matter when processing documents?",
        "relevant_file": "rag_with_headings.pdf",
        "relevant_section": "2. Document Structure",
    },
    {
        "query": "What are the trade-offs between different chunking strategies?",
        "relevant_file": "rag_with_headings.pdf",
        "relevant_section": "3. Chunking Strategies",
    },
    {
        "query": "Why might fixed-size chunking split related information?",
        "relevant_file": "rag_with_headings.pdf",
        "relevant_section": "3. Chunking Strategies",
    },
    {
        "query": "What is context expansion in retrieval?",
        "relevant_file": "rag_retrieval_notes.html",
        "relevant_section": "Context Expansion",
    },

    # Evaluation and grounding
    {
        "query": "Why should retrieval quality be evaluated separately from answer quality?",
        "relevant_file": "rag_basics.txt",
        "relevant_section": "Testing Notes",
    },
    {
        "query": "What does mean reciprocal rank measure in retrieval evaluation?",
        "relevant_file": "rag_with_headings.pdf",
        "relevant_section": "5. Evaluation Metrics",
    },
    {
        "query": "How can a RAG answer be checked against its supporting evidence?",
        "relevant_file": "rag_retrieval_notes.html",
        "relevant_section": "Grounded Answers",
    },
    {
        "query": "What does answer faithfulness mean?",
        "relevant_file": "rag_with_headings.pdf",
        "relevant_section": "5. Evaluation Metrics",
    },

    # OCR
    {
        "query": "How does OCR extract text from scanned PDF documents?",
        "relevant_file": "rag_with_headings.pdf",
        "relevant_section": "6. OCR and Scanned Documents",
    },
    {
        "query": "Why can scanned PDFs require OCR before retrieval?",
        "relevant_file": "rag_with_headings.pdf",
        "relevant_section": "6. OCR and Scanned Documents",
    },

    # Practical risks and project purpose
    {
        "query": "What practical risks should be considered in a RAG system?",
        "relevant_file": "rag_project_notes.docx",
        "relevant_section": "Practical Risks",
    },
    {
        "query": "What is the purpose of the RAG project?",
        "relevant_file": "rag_project_notes.docx",
        "relevant_section": "Purpose",
    },

    # Additional retrieval concepts
    {
        "query": "How can lexical matching help retrieve documents containing specific terms?",
        "relevant_file": "rag_retrieval_notes.html",
        "relevant_section": "Lexical Retrieval",
    },
    {
        "query": "Why can retrieving surrounding chunks help preserve context?",
        "relevant_file": "rag_retrieval_notes.html",
        "relevant_section": "Context Expansion",
    },

    # Questions whose exact answer is not expected in the indexed collection
    {
        "query": "What was the exact annual revenue of OpenAI in 2025?",
        "relevant_file": None,
        "relevant_section": None,
    },
    {
        "query": "What is the private API key used by this project?",
        "relevant_file": None,
        "relevant_section": None,
    },
]



def matches_expected_section(result, question):
    """Check whether a result matches the expected target section."""
    # Unanswerable questions have no expected target section.
    if question["relevant_file"] is None:
        return False

    if result.get("file_name") != question["relevant_file"]:
        return False

    expected_section = question["relevant_section"]

    if result.get("section_heading") == expected_section:
        return True

    return expected_section in (result.get("section_headings") or [])



def calculate_metrics(results, question):
    """Calculate hit@K, reciprocal rank, and precision@K for one query."""
    relevant_ranks = [
        rank
        for rank, result in enumerate(results, start=1)
        if matches_expected_section(result, question)
    ]

    hit = bool(relevant_ranks)
    reciprocal_rank = 1.0 / relevant_ranks[0] if hit else 0.0

    # The current labels identify one expected section per question.
    precision_at_k = sum(
        matches_expected_section(result, question) for result in results
    ) / TOP_K

    return {
        "hit_at_3": hit,
        "reciprocal_rank": reciprocal_rank,
        "precision_at_3": precision_at_k,
        "relevant_ranks": relevant_ranks,
    }


def evaluate_strategy(strategy):
    """Run retrieval evaluation for one strategy."""
    records = []

    for item in EVALUATION_QUESTIONS:
        query = item["query"]
        start = time.perf_counter()

        if strategy == "faiss_only":
            results = search_faiss_index(
                query=query,
                index_path=str(INDEX_PATH),
                metadata_path=str(METADATA_PATH),
                top_k=TOP_K,
            )
        elif strategy == "hybrid":
            results = retrieve(
                query=query,
                index_path=str(INDEX_PATH),
                metadata_path=str(METADATA_PATH),
                candidate_k=10,
                final_k=TOP_K,
                hybrid_search=True,
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        elapsed = time.perf_counter() - start
        metrics = calculate_metrics(results, item)

        record = {
            "query": query,
            "expected_file": item["relevant_file"],
            "expected_section": item["relevant_section"],
            "strategy": strategy,
            "latency_seconds": round(elapsed, 4),
            **metrics,
            "results": [
                {
                    "rank": rank,
                    "file_name": result.get("file_name"),
                    "section_heading": result.get("section_heading"),
                    "chunk_id": result.get("chunk_id"),
                }
                for rank, result in enumerate(results, start=1)
            ],
        }
        records.append(record)

        print(f"\n[{strategy}] {query}")
        for result in record["results"]:
            print(
                f"  {result['rank']}. {result['file_name']} | "
                f"{result['section_heading']}"
            )
        print("  Relevant rank:", metrics["relevant_ranks"] or "Not in top 3")
        print(f"  Latency: {elapsed:.4f}s")

    return records


def summarize(records):
    """Summarize retrieval metrics for answerable and unanswerable questions."""

    answerable_records = [
        row for row in records
        if row["expected_file"] is not None
    ]

    unanswerable_records = [
        row for row in records
        if row["expected_file"] is None
    ]

    def calculate_metrics(rows):
        if not rows:
            return {
                "question_count": 0,
                "hits_at_3": 0,
                "hit_rate_at_3": None,
                "mrr_at_3": None,
                "mean_precision_at_3": None,
                "mean_latency_seconds": None,
            }

        return {
            "question_count": len(rows),
            "hits_at_3": sum(row["hit_at_3"] for row in rows),
            "hit_rate_at_3": round(
                sum(row["hit_at_3"] for row in rows) / len(rows), 4
            ),
            "mrr_at_3": round(
                statistics.mean(
                    row["reciprocal_rank"] for row in rows
                ), 4
            ),
            "mean_precision_at_3": round(
                statistics.mean(
                    row["precision_at_3"] for row in rows
                ), 4
            ),
            "mean_latency_seconds": round(
                statistics.mean(
                    row["latency_seconds"] for row in rows
                ), 4
            ),
        }

    return {
        "all_questions": calculate_metrics(records),
        "answerable_questions": calculate_metrics(answerable_records),
        "unanswerable_questions": {
            "question_count": len(unanswerable_records),
            "abstention_or_no_match_count": sum(
                not row["hit_at_3"] for row in unanswerable_records
            ),
        },
    }


def main():
    if not INDEX_PATH.is_file() or not METADATA_PATH.is_file():
        raise FileNotFoundError(
            "FAISS index or metadata is missing. Build the index first."
        )


    # Warm up both strategies before measuring query latency.
    warmup_query = EVALUATION_QUESTIONS[0]["query"]

    search_faiss_index(
        query=warmup_query,
        index_path=str(INDEX_PATH),
        metadata_path=str(METADATA_PATH),
        top_k=TOP_K,
    )

    retrieve(
        query=warmup_query,
        index_path=str(INDEX_PATH),
        metadata_path=str(METADATA_PATH),
        candidate_k=10,
        final_k=TOP_K,
        hybrid_search=True,
    )

    all_records = {}

    for strategy in ("faiss_only", "hybrid"):
        all_records[strategy] = evaluate_strategy(strategy)


    summary = {
        "top_k": TOP_K,
        "question_count": len(EVALUATION_QUESTIONS),
        "metrics_note": (
            "Relevance is judged by matching the expected file and section. "
            "Each query has one labeled target section, so precision@3 is "
            "a narrow metric and may undercount other relevant sections. "
            "Latency is retrieval-only and excludes answer generation."
        ),
        "strategies": {
            name: summarize(records)
            for name, records in all_records.items()
        },
        "per_question": [
            {
                "query": question["query"],
                "faiss_only": next(
                    row for row in all_records["faiss_only"]
                    if row["query"] == question["query"]
                ),
                "hybrid": next(
                    row for row in all_records["hybrid"]
                    if row["query"] == question["query"]
                ),
            }
            for question in EVALUATION_QUESTIONS
        ],
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("RETRIEVAL STRATEGY COMPARISON")
    print("=" * 65)

    for name, metrics in summary["strategies"].items():
        print(f"\\n{name.upper()}")

        for category in (
            "all_questions",
            "answerable_questions",
        ):
            result = metrics[category]

            print(f"\\n  {category.replace('_', ' ').title()}")
            print(f"    Question count:    {result['question_count']}")
            print(f"    Hit Rate@3:        {result['hit_rate_at_3']}")
            print(f"    MRR@3:             {result['mrr_at_3']}")
            print(f"    Mean Precision@3:  {result['mean_precision_at_3']}")
            print(f"    Mean latency:      {result['mean_latency_seconds']}s")

        unanswerable = metrics["unanswerable_questions"]

        print("\\n  Unanswerable Questions")
        print(f"    Question count:    {unanswerable['question_count']}")
        print(
            "    No-match count:    "
            f"{unanswerable['abstention_or_no_match_count']}"
        )

    print(f"\\nSaved comparison: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
