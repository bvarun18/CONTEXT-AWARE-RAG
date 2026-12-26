
"""Tests for question-focused evidence selection."""

from unittest.mock import patch

import pytest

from src.generation.evidence_selector import select_relevant_evidence


@pytest.fixture
def sample_candidates():
    return [
        {
            "chunk_id": "nll",
            "text": "The training objective is the negative log likelihood of the positive passage.",
            "page_numbers": [3],
            "section_headings": ["3.2 Training"],
        },
        {
            "chunk_id": "in_batch",
            "text": "In-batch negatives use other passages in the same minibatch as negatives.",
            "page_numbers": [4],
            "section_headings": ["3.2 Training"],
        },
        {
            "chunk_id": "reader",
            "text": "The reader is trained using marginal log likelihood over answer spans.",
            "page_numbers": [7],
            "section_headings": ["6.1 Reader Training"],
        },
        {
            "chunk_id": "appendix",
            "text": "Joint training combines retrieval and reader losses.",
            "page_numbers": [12],
            "section_headings": ["Appendix D"],
        },
    ]


def test_selects_complementary_passages_and_preserves_metadata(
    sample_candidates,
):
    with patch(
        "src.generation.evidence_selector._call_selector_model",
        return_value='{"selected_ids": [1, 2]}',
    ):
        selected = select_relevant_evidence(
            "How are the encoders trained using the negative log likelihood objective?",
            sample_candidates,
        )

    assert [item["chunk_id"] for item in selected] == [
        "nll",
        "in_batch",
    ]
    assert selected[0]["page_numbers"] == [3]
    assert selected[1]["section_headings"] == ["3.2 Training"]
    assert selected[0] is sample_candidates[0]


def test_returns_empty_when_no_passage_is_relevant(sample_candidates):
    with patch(
        "src.generation.evidence_selector._call_selector_model",
        return_value='{"selected_ids": []}',
    ):
        selected = select_relevant_evidence(
            "What is the weather on Mars?",
            sample_candidates,
        )

    assert selected == []


@pytest.mark.parametrize("question", ["", "   ", None])
def test_rejects_empty_question(question, sample_candidates):
    with pytest.raises(ValueError):
        select_relevant_evidence(question, sample_candidates)


def test_returns_empty_for_empty_candidates():
    selected = select_relevant_evidence(
        "What is the training objective?",
        [],
    )

    assert selected == []


@pytest.mark.parametrize(
    "response",
    [
        '{"selected_ids": [0]}',
        '{"selected_ids": [5]}',
        '{"selected_ids": ["1"]}',
        '{"selected_ids": [true]}',
        '{"selected_ids": "1"}',
        '{"wrong_key": [1]}',
        "not valid JSON",
    ],
)
def test_rejects_invalid_selector_response(
    sample_candidates,
    response,
):
    with patch(
        "src.generation.evidence_selector._call_selector_model",
        return_value=response,
    ):
        with pytest.raises(ValueError):
            select_relevant_evidence(
                "What is the training objective?",
                sample_candidates,
            )


def test_rejects_non_dictionary_candidate():
    with pytest.raises(ValueError):
        select_relevant_evidence(
            "What is the training objective?",
            ["not a candidate dictionary"],
        )


def test_deduplicates_selected_ids_and_preserves_original_order(
    sample_candidates,
):
    with patch(
        "src.generation.evidence_selector._call_selector_model",
        return_value='{"selected_ids": [2, 1, 2]}',
    ):
        selected = select_relevant_evidence(
            "What is the training objective?",
            sample_candidates,
        )

    assert [item["chunk_id"] for item in selected] == ["nll", "in_batch"]
def test_selector_neighbor_expansion_adds_same_section_neighbors():
    candidates = [
        {
            "chunk_id": "selected",
            "document_id": "doc_1",
            "chunk_index": 1,
            "section_headings": ["RAG"],
            "text": "RAG combines retrieval with language generation.",
        },
        {
            "chunk_id": "neighbor",
            "document_id": "doc_1",
            "chunk_index": 2,
            "section_headings": ["RAG"],
            "text": "The retriever searches for relevant passages.",
        },
        {
            "chunk_id": "other_section",
            "document_id": "doc_1",
            "chunk_index": 3,
            "section_headings": ["Evaluation"],
            "text": "Recall measures relevant retrieved items.",
        },
        {
            "chunk_id": "other_document",
            "document_id": "doc_2",
            "chunk_index": 2,
            "section_headings": ["RAG"],
            "text": "An unrelated document.",
        },
    ]

    with patch(
        "src.generation.evidence_selector._call_selector_model",
        return_value='{"selected_ids": [1]}',
    ):
        selected = select_relevant_evidence(
            "What is RAG?",
            candidates,
        )

    assert [item["chunk_id"] for item in selected] == [
        "selected",
    ]

def test_selector_neighbor_expansion_can_add_irrelevant_adjacent_chunk():
    candidates = [
        {
            "chunk_id": "selected",
            "document_id": "doc_1",
            "chunk_index": 1,
            "section_headings": ["RAG"],
            "text": "RAG combines retrieval with language generation.",
        },
        {
            "chunk_id": "irrelevant_neighbor",
            "document_id": "doc_1",
            "chunk_index": 2,
            "section_headings": ["RAG"],
            "text": "The system was tested on a collection of weather reports.",
        },
    ]

    with patch(
        "src.generation.evidence_selector._call_selector_model",
        return_value='{"selected_ids": [1]}',
    ):
        selected = select_relevant_evidence(
            "What is RAG?",
            candidates,
        )

    assert [item["chunk_id"] for item in selected] == [
        "selected",
        
    ]