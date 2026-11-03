
"""Tests for grounded answer generation."""

from unittest.mock import patch

import pytest

from src.generation.answer_generator import (
    INSUFFICIENT_EVIDENCE,
    generate_answer,
)


@pytest.fixture
def sample_chunk():
    return {
        "chunk_id": "chunk_test_01",
        "document_id": "rag_with_headings",
        "file_name": "rag_with_headings.pdf",
        "file_type": "pdf",
        "page_number": 1,
        "page_numbers": [1],
        "section_heading": "4. Retrieval and Ranking",
        "section_headings": ["4. Retrieval and Ranking"],
        "text": (
            "RAG combines document retrieval with language generation."
        ),
        "context_text": (
            "Section: 4. Retrieval and Ranking\n\n"
            "RAG combines document retrieval with language generation."
        ),
    }


def test_generate_answer_preserves_source_metadata(sample_chunk):
    with (
        patch(
            "src.generation.answer_generator.retrieve",
            return_value=[sample_chunk],
        ),
        patch(
            "src.generation.answer_generator._call_ollama",
            return_value="RAG combines retrieval and generation [1].",
        ),
        patch(
            "src.generation.answer_generator._verify_citation_support",
            return_value=True,
        ),
    ):
        result = generate_answer("What is RAG?")

    assert result["answer"] == "RAG combines retrieval and generation [1]."
    assert len(result["sources"]) == 1

    source = result["sources"][0]
    assert source["citation_id"] == 1
    assert source["file_name"] == "rag_with_headings.pdf"
    assert source["page_numbers"] == [1]
    assert source["sections"] == ["4. Retrieval and Ranking"]
    assert result["grounded"] is True


def test_empty_retrieval_does_not_call_model():
    with (
        patch(
            "src.generation.answer_generator.retrieve",
            return_value=[],
        ),
        patch(
            "src.generation.answer_generator._call_ollama",
        ) as model_call,
    ):
        result = generate_answer("Question with no evidence")

    assert result["answer"] == INSUFFICIENT_EVIDENCE
    assert result["sources"] == []
    assert result["grounded"] is False
    model_call.assert_not_called()


@pytest.mark.parametrize("question", ["", "   ", None])
def test_rejects_empty_question(question):
    with pytest.raises(ValueError):
        generate_answer(question)


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        generate_answer("What is RAG?", top_k=top_k)


def test_model_receives_evidence_and_citation_id(sample_chunk):
    with (
        patch(
            "src.generation.answer_generator.retrieve",
            return_value=[sample_chunk],
        ),
        patch(
            "src.generation.answer_generator._call_ollama",
            return_value="RAG combines retrieval and generation [1].",
        ) as model_call,
        patch(
            "src.generation.answer_generator._verify_citation_support",
            return_value=True,
        ),
    ):
        generate_answer("What is RAG?")

    prompt = model_call.call_args.kwargs["prompt"]

    assert "What is RAG?" in prompt
    assert "[1]" in prompt
    assert "rag_with_headings.pdf" in prompt
    assert "4. Retrieval and Ranking" in prompt
    assert "RAG combines document retrieval" in prompt


def test_missing_page_and_section_are_supported():
    chunk = {
        "chunk_id": "chunk_text_01",
        "file_name": "rag_basics.txt",
        "page_number": None,
        "page_numbers": [],
        "section_heading": "RAG Basics",
        "section_headings": ["RAG Basics"],
        "text": "RAG combines retrieval with language generation.",
    }

    with (
        patch(
            "src.generation.answer_generator.retrieve",
            return_value=[chunk],
        ),
        patch(
            "src.generation.answer_generator._call_ollama",
            return_value="RAG combines retrieval and generation [1].",
        ),
        patch(
            "src.generation.answer_generator._verify_citation_support",
            return_value=True,
        ),
    ):
        result = generate_answer("What is RAG?")

    source = result["sources"][0]
    assert source["file_name"] == "rag_basics.txt"
    assert source["page_numbers"] == []
    assert source["sections"] == ["RAG Basics"]


def test_ollama_failure_is_reported(sample_chunk):
    with (
        patch(
            "src.generation.answer_generator.retrieve",
            return_value=[sample_chunk],
        ),
        patch(
            "src.generation.answer_generator._call_ollama",
            side_effect=RuntimeError("Ollama unavailable"),
        ),
    ):
        with pytest.raises(RuntimeError, match="Ollama unavailable"):
            generate_answer("What is RAG?")


def test_valid_inline_citations_are_accepted():
    from src.generation.answer_generator import _validate_citations

    answer = (
        "The retriever selects documents based on the query [1]. "
        "The generator produces the answer [2]."
    )

    assert _validate_citations(answer, {1, 2}) is True


def test_answer_without_citations_is_rejected():
    from src.generation.answer_generator import _validate_citations

    answer = "The retriever selects documents based on the query."

    assert _validate_citations(answer, {1}) is False


def test_invalid_citation_id_is_rejected():
    from src.generation.answer_generator import _validate_citations

    answer = "The retriever selects documents based on the query [3]."

    assert _validate_citations(answer, {1, 2}) is False


def test_uncited_factual_sentence_is_rejected():
    from src.generation.answer_generator import _validate_citations

    answer = (
        "The retriever selects documents based on the query [1]. "
        "The generator produces the answer."
    )

    assert _validate_citations(answer, {1, 2}) is False


def test_multiple_valid_citations_are_accepted():
    from src.generation.answer_generator import _validate_citations

    answer = (
        "RAG combines retrieval and generation [1, 2]. "
        "The retriever selects relevant documents [1]."
    )

    assert _validate_citations(answer, {1, 2}) is True


def test_citation_support_accepts_supported_claim(monkeypatch):
    from src.generation.answer_generator import _verify_citation_support

    monkeypatch.setattr(
        "src.generation.answer_generator._call_ollama",
        lambda **kwargs: "SUPPORTED",
    )

    answer = "The retriever learns to retrieve the same documents [1]."

    sources = [
        {
            "citation_id": 1,
            "text": (
                "The retrieval component would collapse and learn "
                "to retrieve the same documents regardless of input."
            ),
        }
    ]

    assert _verify_citation_support(answer, sources) is True


def test_citation_support_rejects_unsupported_claim(monkeypatch):
    from src.generation.answer_generator import _verify_citation_support

    monkeypatch.setattr(
        "src.generation.answer_generator._call_ollama",
        lambda **kwargs: "UNSUPPORTED",
    )

    answer = "The model was trained for 100 hours [1]."

    sources = [
        {
            "citation_id": 1,
            "text": "The retriever learns to retrieve the same documents.",
        }
    ]

    assert _verify_citation_support(answer, sources) is False


def test_citation_support_rejects_uncertain_verification(monkeypatch):
    from src.generation.answer_generator import _verify_citation_support

    monkeypatch.setattr(
        "src.generation.answer_generator._call_ollama",
        lambda **kwargs: "UNCERTAIN",
    )

    answer = "The retriever learns to retrieve the same documents [1]."

    sources = [
        {
            "citation_id": 1,
            "text": "The retriever learns to retrieve the same documents.",
        }
    ]

    assert _verify_citation_support(answer, sources) is False

def test_standalone_citation_marker_is_ignored_by_verifier(monkeypatch):
    from src.generation.answer_generator import _verify_citation_support

    verifier_calls = []

    def mock_verifier(**kwargs):
        verifier_calls.append(kwargs["prompt"])
        return "SUPPORTED"

    monkeypatch.setattr(
        "src.generation.answer_generator._call_ollama",
        mock_verifier,
    )

    answer = (
        "The FEVER 3-way accuracy is 75.1 [1]. "
        "The FEVER 2-way accuracy is 91.6 [1].\n\n"
        "[1]"
    )

    sources = [
        {
            "citation_id": 1,
            "text": (
                "Table 6: Ablations on the dev set. "
                "RAG-Token-BM25 has FEVER 3-way accuracy 75.1 "
                "and FEVER 2-way accuracy 91.6."
            ),
        }
    ]

    assert _verify_citation_support(answer, sources) is True

    # Only the two factual sentences should reach the verifier.
    assert len(verifier_calls) == 2


def test_standalone_citation_marker_is_recognized():
    from src.generation.answer_generator import _is_citation_only

    assert _is_citation_only("[1]") is True
    assert _is_citation_only("[1, 2]") is True
    assert _is_citation_only("[1]\n[2]") is True
    assert _is_citation_only("The result is 75.1 [1].") is False