from unittest.mock import patch

import pytest

from src.retrieval.retriever import retrieve


def test_retrieve_returns_final_top_k_results():
    candidates = [
        {
            "text": "weather forecast",
            "context_text": "weather forecast",
            "faiss_score": 0.9,
        },
        {
            "text": "context expansion restores nearby evidence",
            "context_text": "context expansion restores nearby evidence",
            "faiss_score": 0.7,
        },
        {
            "text": "retrieval selects relevant evidence",
            "context_text": "retrieval selects relevant evidence",
            "faiss_score": 0.6,
        },
        {
            "text": "unrelated cooking instructions",
            "context_text": "unrelated cooking instructions",
            "faiss_score": 0.5,
        },
    ]

    with patch(
        "src.retrieval.retriever.search_faiss_index",
        return_value=candidates,
    ) as mocked_search:
        results = retrieve(
            query="How does context expansion restore evidence?",
            candidate_k=4,
            final_k=2,
        )

    mocked_search.assert_called_once()
    assert len(results) == 2
    assert all("bm25_score" in item for item in results)
    assert all("original_dense_rank" in item for item in results)


def test_retrieve_preserves_original_metadata():
    candidates = [
        {
            "text": "Context expansion restores nearby evidence.",
            "context_text": "Context expansion restores nearby evidence.",
            "faiss_score": 0.8,
            "file_name": "retrieval_notes.html",
            "section_heading": "Context Expansion",
            "chunk_id": "chunk_001",
        }
    ]

    with patch(
        "src.retrieval.retriever.search_faiss_index",
        return_value=candidates,
    ):
        results = retrieve("What is context expansion?")

    assert len(results) == 1
    assert results[0]["file_name"] == "retrieval_notes.html"
    assert results[0]["section_heading"] == "Context Expansion"
    assert results[0]["chunk_id"] == "chunk_001"


def test_retrieve_rejects_empty_query():
    with pytest.raises(ValueError, match="Query must not be empty"):
        retrieve("   ")


@pytest.mark.parametrize(
    ("candidate_k", "final_k"),
    [(0, 3), (-1, 3), (10, 0), (10, -1)],
)
def test_retrieve_rejects_invalid_result_limits(candidate_k, final_k):
    with pytest.raises(ValueError):
        retrieve(
            "What is RAG?",
            candidate_k=candidate_k,
            final_k=final_k,
        )


def test_retrieve_handles_no_candidates():
    with patch(
        "src.retrieval.retriever.search_faiss_index",
        return_value=[],
    ):
        results = retrieve("What is RAG?")

    assert results == []
