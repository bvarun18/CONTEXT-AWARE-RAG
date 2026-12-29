from unittest.mock import patch

import pytest

from src.retrieval.retriever import (
    retrieve,
    retrieve_from_collection,
    _expand_context,
)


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
def test_expand_context_rejects_irrelevant_neighbor():
    selected = [
        {
            "document_id": "doc_1",
            "chunk_id": "chunk_1",
            "chunk_index": 1,
            "section_heading": "RAG",
            "text": "RAG combines document retrieval with language generation.",
        }
    ]

    all_chunks = selected + [
        {
            "document_id": "doc_1",
            "chunk_id": "chunk_2",
            "chunk_index": 2,
            "section_heading": "RAG",
            "text": "The weather forecast predicts heavy rainfall tomorrow.",
        }
    ]

    class FakeEmbeddingModel:
        def encode(self, texts, **kwargs):
            if texts == ["What is RAG?"]:
                return [[1.0, 0.0]]

            if texts == [
                "The weather forecast predicts heavy rainfall tomorrow."
            ]:
                return [[0.0, 1.0]]

            raise AssertionError(f"Unexpected embedding input: {texts}")

    with patch(
        "src.retrieval.retriever._get_embedding_model",
        return_value=FakeEmbeddingModel(),
    ):
        expanded = _expand_context(
            selected=selected,
            all_chunks=all_chunks,
            query="What is RAG?",
            neighbors=1,
            same_section_only=True,
            similarity_threshold=0.35,
        )

    assert [item["chunk_id"] for item in expanded] == ["chunk_1"]

def test_expand_context_includes_relevant_neighbor():
    selected = [
        {
            "document_id": "doc_1",
            "chunk_id": "chunk_1",
            "chunk_index": 1,
            "section_heading": "RAG",
            "text": "RAG combines document retrieval with language generation.",
        }
    ]

    all_chunks = selected + [
        {
            "document_id": "doc_1",
            "chunk_id": "chunk_2",
            "chunk_index": 2,
            "section_heading": "RAG",
            "text": "The retriever searches for relevant passages.",
        }
    ]

    class FakeEmbeddingModel:
        def encode(self, texts, **kwargs):
            if texts == ["What is RAG?"]:
                return [[1.0, 0.0]]

            if texts == [
                "The retriever searches for relevant passages."
            ]:
                return [[0.8, 0.6]]

            raise AssertionError(f"Unexpected embedding input: {texts}")

    with patch(
        "src.retrieval.retriever._get_embedding_model",
        return_value=FakeEmbeddingModel(),
    ):
        # Legacy interleave mode inserts neighbor as a separate list entry.
        interleaved = _expand_context(
            selected=selected,
            all_chunks=all_chunks,
            query="What is RAG?",
            neighbors=1,
            same_section_only=True,
            similarity_threshold=0.35,
            expansion_mode="interleave",
        )
        # New default attach mode keeps exact anchor slot intact and attaches neighbor text.
        attached = _expand_context(
            selected=selected,
            all_chunks=all_chunks,
            query="What is RAG?",
            neighbors=1,
            same_section_only=True,
            similarity_threshold=0.35,
        )

    assert [item["chunk_id"] for item in interleaved] == [
        "chunk_1",
        "chunk_2",
    ]
    assert interleaved[1]["context_similarity_score"] == pytest.approx(0.8)
    assert interleaved[1]["expanded_context"] is True

    assert [item["chunk_id"] for item in attached] == ["chunk_1"]
    assert attached[0]["expanded_context"] is True
    assert attached[0]["expansion_mode"] == "attach"
    assert attached[0]["expanded_neighbor_ids"] == ["chunk_2"]
    assert attached[0]["original_text"] == selected[0]["text"]
    assert "RAG combines document retrieval with language generation." in attached[0]["text"]
    assert "The retriever searches for relevant passages." in attached[0]["text"]
    assert attached[0]["context_similarity_score"] == pytest.approx(0.8)


def test_expand_context_attach_preserves_topk_dedupes_overlap_and_respects_budget():
    from src.retrieval.retriever import _dedupe_overlap_text, _needs_context_expansion

    # Overlap deduplication removes shared boundary words cleanly.
    anchor = "alpha beta gamma delta epsilon zeta"
    neighbor = "delta epsilon zeta eta theta iota"
    assert _dedupe_overlap_text(anchor, neighbor, is_after=True) == "eta theta iota"

    # Selective trigger skips long complete factual anchors, triggers on incomplete/how/why/compare.
    long_complete = {"text": "Sentence " + " ".join(["word"] * 139) + "."}
    assert _needs_context_expansion(long_complete, "What port does HTTP use?") is False
    assert _needs_context_expansion(long_complete, "How does the pipeline work?") is True
    assert _needs_context_expansion({"text": "Short complete sentence."}, "What port?") is True
    assert _needs_context_expansion({"text": " ".join(["word"] * 140)}, "What port?") is True

    # Two anchors stay length 2, and a selected anchor is never re-attached as a neighbor.
    a1 = {
        "document_id": "doc_1", "file_name": "d1.pdf", "chunk_id": "c1", "chunk_index": 1,
        "section_heading": "Methods", "page_number": 2, "text": anchor,
    }
    a2 = {
        "document_id": "doc_1", "file_name": "d1.pdf", "chunk_id": "c2", "chunk_index": 2,
        "section_heading": "Methods", "page_number": 2, "text": neighbor,
    }
    n3 = {
        "document_id": "doc_1", "file_name": "d1.pdf", "chunk_id": "c3", "chunk_index": 3,
        "section_heading": "Methods", "page_number": 3,
        "text": " ".join(f"extra{i}" for i in range(120)),
    }
    other_sec = {
        "document_id": "doc_1", "file_name": "d1.pdf", "chunk_id": "c0", "chunk_index": 0,
        "section_heading": "Unrelated", "page_number": 1, "text": "Should not be attached.",
    }

    import numpy as np

    class AlwaysHighModel:
        def encode(self, texts, **kwargs):
            return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)

    with patch("src.retrieval.retriever._get_embedding_model", return_value=AlwaysHighModel()):
        out = _expand_context(
            selected=[a1, a2],
            all_chunks=[other_sec, a1, a2, n3],
            query="Explain the methods step by step",
            neighbors=1,
            same_section_only=True,
            similarity_threshold=0.35,
            expansion_mode="attach",
            max_expansion_tokens=45,
        )

    assert [x["chunk_id"] for x in out] == ["c1", "c2"]
    assert out[0]["expanded_context"] is False  # c0 is different section, c2 is already anchor
    assert out[1]["expanded_context"] is True
    assert out[1]["expanded_neighbor_ids"] == ["c3"]
    assert out[1]["expanded_tokens_added"] <= 50.0
    assert out[1]["page_number"] == 2
    assert out[1]["page_numbers"] == [2, 3]
    assert "Should not be attached." not in out[0]["text"]

def test_instruction_example_detection():
    from src.retrieval.retriever import _is_instruction_example

    instruction_chunk = {
        "metadata": {
            "source_metadata": {
                "is_instruction_example": True,
            }
        }
    }

    normal_chunk = {
        "metadata": {
            "source_metadata": {
                "is_instruction_example": False,
            }
        }
    }

    assert _is_instruction_example(instruction_chunk) is True
    assert _is_instruction_example(normal_chunk) is False
    assert _is_instruction_example({"metadata": {}}) is False


def test_collection_excludes_instruction_examples_when_enabled(tmp_path):
    upload_id = "test_upload_001"
    index_dir = tmp_path / upload_id / "index"
    index_dir.mkdir(parents=True)

    index_path = index_dir / "faiss.index"
    metadata_path = index_dir / "faiss_metadata.json"

    index_path.touch()
    metadata_path.touch()

    instruction_chunk = {
        "chunk_id": "chunk_instruction",
        "chunk_index": 0,
        "text": "Instruction What is the capital of France? Need retrieval?",
        "metadata": {
            "source_metadata": {
                "is_instruction_example": True,
            }
        },
    }

    normal_chunk = {
        "chunk_id": "chunk_normal",
        "chunk_index": 1,
        "text": "Authentication verifies the identity of a user.",
        "metadata": {
            "source_metadata": {
                "is_instruction_example": False,
            }
        },
    }

    documents = [{"upload_id": upload_id}]

    with (
        patch(
            "src.retrieval.retriever._load_all_chunks",
            return_value=[instruction_chunk, normal_chunk],
        ),
        patch(
            "src.retrieval.retriever.retrieve",
            return_value=[instruction_chunk, normal_chunk],
        ),
        patch(
            "src.retrieval.retriever.rerank_with_cross_encoder",
            side_effect=lambda query, candidates: candidates,
        ),
    ):
        results = retrieve_from_collection(
            query="What is authentication?",
            documents=documents,
            uploads_root=tmp_path,
            candidate_k=2,
            final_k=2,
            exclude_instruction_examples=True,
        )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "chunk_normal"


def test_collection_keeps_instruction_examples_when_filter_disabled(tmp_path):
    upload_id = "test_upload_002"
    index_dir = tmp_path / upload_id / "index"
    index_dir.mkdir(parents=True)

    (index_dir / "faiss.index").touch()
    (index_dir / "faiss_metadata.json").touch()

    instruction_chunk = {
        "chunk_id": "chunk_instruction",
        "chunk_index": 0,
        "text": "Instruction What is the capital of France? Need retrieval?",
        "metadata": {
            "source_metadata": {
                "is_instruction_example": True,
            }
        },
    }

    normal_chunk = {
        "chunk_id": "chunk_normal",
        "chunk_index": 1,
        "text": "Authentication verifies the identity of a user.",
        "metadata": {
            "source_metadata": {
                "is_instruction_example": False,
            }
        },
    }

    documents = [{"upload_id": upload_id}]

    with (
        patch(
            "src.retrieval.retriever._load_all_chunks",
            return_value=[instruction_chunk, normal_chunk],
        ),
        patch(
            "src.retrieval.retriever.retrieve",
            return_value=[instruction_chunk, normal_chunk],
        ),
        patch(
            "src.retrieval.retriever.rerank_with_cross_encoder",
            side_effect=lambda query, candidates: candidates,
        ),
    ):
        results = retrieve_from_collection(
            query="What is authentication?",
            documents=documents,
            uploads_root=tmp_path,
            candidate_k=2,
            final_k=2,
            exclude_instruction_examples=False,
        )

    assert len(results) == 2
    assert {
        item["chunk_id"] for item in results
    } == {"chunk_instruction", "chunk_normal"}   