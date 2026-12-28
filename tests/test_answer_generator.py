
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
        patch(
            "src.generation.answer_generator._verify_question_coverage",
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
        patch(
            "src.generation.answer_generator._verify_question_coverage",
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
        patch(
            "src.generation.answer_generator._verify_question_coverage",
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

    answer = "The retriever might adapt to retrieve identical documents [1]."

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

def test_remove_duplicate_sentences_preserves_first_occurrence():
    from src.generation.answer_generator import _remove_duplicate_sentences

    answer = (
        "RAG combines retrieval and generation [1].\n\n"
        "RAG combines retrieval and generation [2].\n\n"
        "Hybrid retrieval combines dense and lexical search [3]."
    )

    result = _remove_duplicate_sentences(answer)

    assert result == (
        "RAG combines retrieval and generation [1].\n\n"
        "Hybrid retrieval combines dense and lexical search [3]."
    )


def test_remove_duplicate_sentences_preserves_distinct_details():
    from src.generation.answer_generator import _remove_duplicate_sentences

    answer = (
        "The system uses dense retrieval [1].\n\n"
        "The system uses BM25 lexical retrieval [2]."
    )

    result = _remove_duplicate_sentences(answer)

    assert result == answer


def test_remove_duplicate_sentences_preserves_distinct_metrics():
    from src.generation.answer_generator import _remove_duplicate_sentences

    answer = (
        "FEVER 3-way accuracy is 75.1 [1].\n\n"
        "FEVER 2-way accuracy is 91.6 [1]."
    )

    result = _remove_duplicate_sentences(answer)

    assert result == answer

def test_explicit_abstention_detects_insufficient_evidence():
    from src.generation.answer_generator import _is_explicit_abstention

    answer = (
        "I couldn't find enough relevant evidence in the "
        "available documents to answer this question reliably."
    )

    assert _is_explicit_abstention(answer) is True


def test_partial_evidence_limitation_is_not_full_abstention():
    from src.generation.answer_generator import _is_explicit_abstention

    answer = (
        "Dense retrieval uses embeddings for semantic retrieval. "
        "BM25 provides lexical retrieval. "
        "Limitations of the proposed system are not explicitly "
        "stated in the retrieved evidence."
    )

    assert _is_explicit_abstention(answer) is False


def test_grounded_answer_is_not_abstention():
    from src.generation.answer_generator import _is_explicit_abstention

    answer = (
        "The system combines dense retrieval and BM25 "
        "to perform hybrid retrieval."
    )

    assert _is_explicit_abstention(answer) is False
def test_ranked_passages_use_configured_model(sample_chunk):
    with (
        patch("src.generation.answer_generator._call_ollama", return_value="RAG combines retrieval and generation [1].") as generate,
        patch("src.generation.answer_generator._verify_citation_support", return_value=True) as verify,
        patch("src.generation.answer_generator._verify_question_coverage", return_value=True),
    ):
        result = generate_answer("What is RAG?", retrieved_chunks=[sample_chunk],
                                 model="answer-model", verifier_model="evidence-model")
    assert generate.call_args.kwargs["model"] == "answer-model"
    assert verify.call_args.kwargs["model"] == "evidence-model"
    assert result["answer_verified"]


def test_only_cited_passages_are_returned(sample_chunk):
    other = {**sample_chunk, "chunk_id": "other", "text": "Another passage."}
    with (
        patch("src.generation.answer_generator._call_ollama", return_value="RAG combines retrieval and generation [1]."),
        patch("src.generation.answer_generator._verify_citation_support", return_value=True),
        patch("src.generation.answer_generator._verify_question_coverage", return_value=True),
    ):
        result = generate_answer("What is RAG?", retrieved_chunks=[sample_chunk, other])
    assert [source["citation_id"] for source in result["sources"]] == [1]


def test_aim_fallback_quotes_only_the_source():
    from src.generation.answer_generator import _aim_excerpt

    passage = ("We explore a general approach to combining document retrieval with "
               "language generation for knowledge intensive questions.")
    chunk = {"file_name": "paper.pdf", "upload_id": "abc", "page_numbers": [1],
             "section_heading": "Abstract", "text": passage}
    result = _aim_excerpt("What is the aim of the paper?", [chunk], "test")
    assert passage in result["answer"]
    assert result["sources"][0]["page_number"] == 1
    assert result["answer_method"] == "source_excerpt"
    assert _aim_excerpt("What is the weather?", [chunk], "test") is None


def test_verifier_uses_configured_model(sample_chunk):
    from src.generation.answer_generator import _build_source, _verify_citation_support
    with patch("src.generation.answer_generator._call_ollama", return_value="SUPPORTED") as call:
        assert _verify_citation_support(
            "RAG combines retrieval and generation [1].",
            [_build_source(sample_chunk, 1)], model="custom-model",
        )
    assert call.call_args.kwargs["model"] == "custom-model"

def test_project_aim_uses_explicit_abstract_when_model_unavailable():
    chunk = {
        "file_name": "project.docx", "upload_id": "doc",
        "section_heading": "ABSTRACT",
        "text": "A framework combines retrieval and generation.This project focuses on improving retrieval quality through document structure.",
    }
    with patch("src.generation.answer_generator._call_ollama", side_effect=RuntimeError("offline")):
        result = generate_answer("What is the aim of the project?", retrieved_chunks=[chunk])
    assert result["answer_method"] == "source_excerpt"
    assert result["generation_status"] == "model_unavailable"
    assert "focuses on improving retrieval quality" in result["answer"]
    assert result["sources"][0]["file_name"] == "project.docx"


def test_compound_question_falls_back_to_document_sections():
    chunks = [
        {"file_name": "project.docx", "section_heading": "RESULT AND ANALYSIS",
         "text": "No completed measurements are provided. Evaluation is planned."},
        {"file_name": "project.docx", "section_heading": "METHODOLOGY",
         "text": "The proposed system uses embeddings and BM25. It reranks retrieved passages."},
    ]
    with patch("src.generation.answer_generator._call_ollama", side_effect=RuntimeError("offline")):
        result = generate_answer("What are the findings and technologies?", retrieved_chunks=chunks)
    assert result["generation_status"] == "model_unavailable"
    assert "No completed measurements" in result["answer"]
    assert "embeddings and BM25" in result["answer"]
    assert [s["citation_id"] for s in result["sources"]] == [1, 2]

def test_aim_excerpt_ignores_objective_function_and_prefers_abstract():
    from src.generation.answer_generator import _aim_excerpt
    chunks = [
        {"section_heading": "Introduction", "text": "Regular sentences may be poor surrogates in the objective function."},
        {"section_heading": "Abstract", "text": "In this work, we show that dense retrieval can be trained using question and passage pairs."},
    ]
    result = _aim_excerpt("What is the aim of the paper?", chunks, "test")
    assert "dense retrieval" in result["answer"]
    assert result["sources"][0]["section_heading"] == "Abstract"
    assert _aim_excerpt("What is the aim?", chunks[:1], "test") is None

def test_failed_verification_retries_with_feedback():
    from unittest.mock import patch
    from src.generation.answer_generator import generate_answer
    chunks = [{"file_name": "paper.txt", "text": "The system uses BM25 for lexical retrieval."}]
    with patch("src.generation.answer_generator._call_ollama",
               side_effect=["The system uses semantic search [1].",
                            "The system uses BM25 for lexical retrieval [1]."]) as generate, \
         patch("src.generation.answer_generator._verify_citation_support",
               side_effect=[False, True]), \
         patch("src.generation.answer_generator._verify_question_coverage",
               return_value=True):
        result = generate_answer("How does the system retrieve?", retrieved_chunks=chunks)
    assert result["answer_verified"]
    assert "BM25" in result["answer"]
    assert generate.call_count == 2

def test_exact_cited_sentence_needs_no_model_verdict():
    from unittest.mock import patch
    from src.generation.answer_generator import _verify_citation_support
    with patch("src.generation.answer_generator._call_ollama", side_effect=AssertionError):
        assert _verify_citation_support("The system uses BM25 for lexical retrieval. [1]",
            [{"citation_id": 1, "text": "The system uses BM25 for lexical retrieval."}])

def test_verifier_accepts_verdict_followed_by_explanation():
    from src.generation.answer_generator import _parse_verifier_verdict
    allowed = ("SUPPORTED", "UNSUPPORTED", "UNCERTAIN")
    assert _parse_verifier_verdict("SUPPORTED\n\nThe cited text supports the answer sentence.", allowed) == "SUPPORTED"
    assert _parse_verifier_verdict("VERDICT: UNSUPPORTED\nReason: missing detail.", allowed) == "UNSUPPORTED"
    assert _parse_verifier_verdict("Reason: missing detail.\nUNCERTAIN", allowed) == "UNCERTAIN"
    assert _parse_verifier_verdict("SUPPORTED\nUNSUPPORTED", allowed) is None
    assert _parse_verifier_verdict("The claim is not supported.", allowed) is None

def test_clean_model_wrappers_without_changing_claims():
    from src.generation.answer_generator import _clean_generated_answer
    answer = r"Here are the answers to the question: \*\*Methods:\*\* The system uses BM25 [1]."
    cleaned = _clean_generated_answer(answer, "What methods are used?")
    assert "Here are" not in cleaned
    assert r"\*" not in cleaned
    assert "The system uses BM25 [1]." in cleaned


def test_explicit_abstention_is_not_overridden_by_section_excerpts():
    chunks = [
        {
            "file_name": "paper.docx",
            "section_heading": "ABSTRACT",
            "text": "This project focuses on retrieval quality and document chunking.",
        }
    ]
    with patch(
        "src.generation.answer_generator._call_ollama",
        return_value=INSUFFICIENT_EVIDENCE,
    ):
        result = generate_answer(
            "What is the aim of the project regarding quantum teleportation?",
            retrieved_chunks=chunks,
        )
    assert result["answer"] == INSUFFICIENT_EVIDENCE
    assert result["grounded"] is False
    assert result["answer_verified"] is False
    assert result["verification_status"] == "abstained"
    assert result["sources"] == []
    assert len(result["retrieved_sources"]) == 1


def test_build_prompt_includes_information_requirements(sample_chunk):
    from src.generation.answer_generator import _build_prompt

    prompt = _build_prompt(
        "Compare dense and lexical retrieval.",
        [sample_chunk],
        information_requirements=["working principles", "similarities and differences"],
    )
    assert "working principles" in prompt
    assert "similarities and differences" in prompt


def test_split_sentences_preserves_abbreviations():
    from src.generation.answer_generator import _split_answer_sentences

    answer = "Hybrid search uses multiple signals, e.g. BM25 and FAISS [1]. Reranking follows [2]."
    parts = _split_answer_sentences(answer)
    assert len(parts) == 2
    assert "e.g. BM25" in parts[0]


def test_exact_quote_with_citation_before_period_skips_verifier():
    from src.generation.answer_generator import _verify_citation_support

    with patch("src.generation.answer_generator._call_ollama", side_effect=AssertionError):
        assert _verify_citation_support(
            "The system uses BM25 for lexical retrieval [1].",
            [{"citation_id": 1, "text": "The system uses BM25 for lexical retrieval."}],
        )


def test_build_source_exposes_retrieval_score(sample_chunk):
    from src.generation.answer_generator import _build_source

    source = _build_source({**sample_chunk, "cross_encoder_score": 4.25}, 1)
    assert source["score"] == 4.25


def test_reranker_handles_stopword_only_query():
    from src.retrieval.reranker import rerank_candidates

    candidates = [
        {"chunk_id": "1", "text": "Document chunk one.", "faiss_score": 0.4},
        {"chunk_id": "2", "text": "Document chunk two.", "faiss_score": 0.8},
    ]
    results = rerank_candidates("what is this", candidates)
    assert len(results) == 2
    assert all(item["query_term_coverage"] == 0.0 for item in results)
    assert results[0]["chunk_id"] == "2"


def test_reranker_uses_consistent_bm25_scale():
    from src.retrieval.reranker import rerank_candidates

    candidates = [
        {
            "chunk_id": "dense_only",
            "text": "BM25 retrieval combines lexical relevance scoring.",
            "faiss_score": 0.8,
        },
        {
            "chunk_id": "bm25_hit",
            "text": "BM25 retrieval combines lexical relevance scoring.",
            "faiss_score": 0.79,
            "bm25_retrieval_score": 99.0,
        },
    ]
    results = rerank_candidates("BM25 lexical scoring", candidates)
    assert results[0]["chunk_id"] == "dense_only"
    assert results[0]["bm25_score"] == results[1]["bm25_score"]


def test_evidence_selection_keeps_recommendations_but_excludes_approval():
    from src.retrieval.evidence_selection import select_passages

    approval = {
        "chunk_id": "approval",
        "section_heading": "RECOMMENDATION",
        "text": "I hereby recommend that the project be approved.",
    }
    findings = {
        "chunk_id": "recs",
        "section_heading": "Conclusion and Recommendations",
        "text": "Key recommendations include adding evaluation benchmarks.",
    }
    selected = select_passages(
        ["recommendations"],
        [[approval, findings]],
        2,
    )
    assert [c["chunk_id"] for c in selected] == ["recs"]


def test_long_list_leadin_is_recognized_as_label():
    from src.generation.answer_generator import _is_heading_only

    label = "To solve the problem in traditional models, the proposed system suggests using a combination of technologies, including:"
    assert _is_heading_only(label) is True
    assert _is_heading_only("The system uses BM25 for lexical retrieval.") is False


def test_partial_verification_keeps_verified_bullets(sample_chunk):
    draft = (
        "The system uses several technologies.\n"
        "- The system uses BM25 for lexical retrieval [1].\n"
        "- The system uses dense embeddings for semantic retrieval [1].\n"
        "- It was trained on Mars [1]."
    )
    def fake_ollama(prompt, **kwargs):
        if "VERDICT: COMPLETE" in prompt:
            return "COMPLETE"
        if "Mars" in prompt:
            return "UNSUPPORTED"
        if "Check whether the cited text supports" in prompt:
            return "SUPPORTED"
        return draft

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        result = generate_answer(
            "What technologies are used?",
            retrieved_chunks=[{
                **sample_chunk,
                "text": "The system uses BM25 for lexical retrieval and dense embeddings for semantic retrieval.",
            }],
        )
    assert result["answer_verified"] is True
    assert result["grounded"] is True
    assert "BM25" in result["answer"]
    assert "Mars" not in result["answer"]


def test_build_prompt_contains_no_hardcoded_domain_facts(sample_chunk):
    from src.generation.answer_generator import _build_prompt

    prompt = _build_prompt(
        "What methods are used?",
        [{**sample_chunk, "text": "The system uses Self-RAG reflection tokens."}],
    )
    assert "BM25" not in prompt
    assert "dense embeddings" not in prompt


def test_comparison_enforces_all_documents_covered():
    chunks = [
        {
            "file_name": "paper5.pdf",
            "section_heading": "Abstract",
            "page_numbers": [1],
            "text": "Ragas evaluates RAG pipelines using reference-free metrics.",
        },
        {
            "file_name": "paper6.pdf",
            "section_heading": "Abstract",
            "page_numbers": [1],
            "text": "SELF-RAG trains a language model to retrieve and critique using reflection tokens.",
        },
    ]
    calls = []

    def fake_ollama(prompt, **kwargs):
        calls.append(prompt)
        if "VERDICT: COMPLETE" in prompt:
            return "COMPLETE"
        if "Check whether the cited text supports" in prompt:
            return "VERDICT: SUPPORTED"
        if "Missing comparison document(s): paper6.pdf" in prompt:
            return (
                "- paper5.pdf introduces Ragas for reference-free evaluation of RAG pipelines [1].\n"
                "- paper6.pdf introduces SELF-RAG to retrieve and critique using reflection tokens [2]."
            )
        # First draft omits paper6.pdf completely.
        return "- paper5.pdf introduces Ragas for reference-free evaluation of RAG pipelines [1]."

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        result = generate_answer(
            "what's difference between these selected projects",
            top_k=2,
            retrieved_chunks=chunks,
        )

    assert result["verification_status"] == "verified"
    assert [s["citation_id"] for s in result["sources"]] == [1, 2]
    assert "paper5.pdf" in result["answer"]
    assert "paper6.pdf" in result["answer"]


def test_comparison_falls_back_to_per_document_excerpts_if_repair_omits_file():
    chunks = [
        {
            "file_name": "paper5.pdf",
            "section_heading": "Abstract",
            "page_numbers": [1],
            "text": "We introduce Ragas, a framework for reference-free evaluation of RAG pipelines.",
        },
        {
            "file_name": "paper6.pdf",
            "section_heading": "Abstract",
            "page_numbers": [1],
            "text": "We introduce SELF-RAG, a framework that enhances factuality using reflection tokens.",
        },
    ]

    def fake_ollama(prompt, **kwargs):
        if "Check whether the cited text supports" in prompt:
            return "VERDICT: SUPPORTED"
        # Both initial draft and repair omit paper6.pdf.
        return "- Ragas evaluates RAG pipelines [1]."

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        result = generate_answer(
            "what's difference between these selected projects",
            top_k=2,
            retrieved_chunks=chunks,
        )

    assert result["verification_status"] == "source_excerpt"
    assert [s["file_name"] for s in result["sources"]] == ["paper5.pdf", "paper6.pdf"]
    assert "paper5.pdf:" in result["answer"]
    assert "paper6.pdf:" in result["answer"]


def test_comparison_prompt_requests_structured_per_file_breakdown():
    from src.generation.answer_generator import _build_prompt

    prompt = _build_prompt(
        "compare these selected papers",
        [
            {"file_name": "paper5.pdf", "section_heading": "Abstract", "text": "Ragas evaluates RAG."},
            {"file_name": "paper6.pdf", "section_heading": "Abstract", "text": "SELF-RAG uses reflection tokens."},
        ],
    )
    assert "paper5.pdf ([1])" in prompt
    assert "paper6.pdf ([2])" in prompt
    assert "model/architecture" in prompt
    assert "methodology/approach" in prompt
    assert "tools/datasets/metrics" in prompt


def test_verifier_rejects_contradictory_supported_verdict():
    from src.generation.answer_generator import _verify_citation_support

    sources = [
        {
            "citation_id": 1,
            "file_name": "paper1.pdf",
            "text": "Large pre-trained language models store factual knowledge in their parameters.",
        }
    ]
    answer = "The metrics used include top-20 accuracy and Bleu points [1]."
    feedback = []
    with patch(
        "src.generation.answer_generator._call_ollama",
        return_value=(
            "The answer sentence provides a specific metric, whereas the cited text "
            "discusses general capabilities.\n\nVERDICT: SUPPORTED"
        ),
    ):
        assert _verify_citation_support(answer, sources, feedback=feedback) is False
    assert feedback and "UNSUPPORTED" in feedback[0]


def test_cleanup_removes_repair_preamble_and_orphan_headings():
    chunks = [
        {
            "file_name": "paper1.pdf",
            "section_heading": "Abstract",
            "page_numbers": [1],
            "text": "RAG combines parametric and non-parametric memory.",
        },
        {
            "file_name": "paper2.pdf",
            "section_heading": "Abstract",
            "page_numbers": [1],
            "text": "DPR uses a dual-encoder framework.",
        },
    ]

    def fake_ollama(prompt, **kwargs):
        if "VERDICT: COMPLETE" in prompt:
            return "COMPLETE"
        if "Check whether the cited text supports" in prompt:
            return "VERDICT: SUPPORTED"
        return (
            "Here is the revised answer with exact citation numbers:\n\n"
            "The tools used are as follows:\n\n"
            "Key differences:\n\n"
            "- paper1.pdf combines parametric and non-parametric memory [1].\n"
            "- paper2.pdf uses a dual-encoder framework [2]."
        )

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        result = generate_answer(
            "compare paper1 and paper2",
            top_k=2,
            retrieved_chunks=chunks,
        )

    assert result["verification_status"] == "verified"
    assert "Here is the revised answer" not in result["answer"]
    assert "The tools used are as follows:" not in result["answer"]
    assert "Key differences:" in result["answer"]


def test_is_heading_only_accepts_filename_labels():
    from src.generation.answer_generator import _is_heading_only

    assert _is_heading_only("**research paper1.pdf:**") is True
    assert _is_heading_only("firstreview2.docx:") is True
    assert _is_heading_only("The method retrieves passages from Wikipedia [1].") is False


def test_clean_excerpt_sentences_skips_fragments_and_figure_dumps():
    from src.generation.answer_generator import _clean_excerpt_sentences

    raw = (
        "to rapid development in RAG studies. "
        "1st 5th 10th 15th 20th Position of Document with the Answer 55 60 65 70 75 Accuracy 20. "
        "Figure 1: Changing the location of relevant information yields a U-shaped curve. "
        "We introduce a dual-encoder framework that learns dense passage representations."
    )
    cleaned = _clean_excerpt_sentences(raw, 4)
    assert cleaned == [
        "We introduce a dual-encoder framework that learns dense passage representations."
    ]


def test_three_plus_doc_comparison_synthesizes_and_verifies_per_document():
    chunks = [
        {
            "file_name": "research paper1.pdf",
            "section_heading": "2 Methods",
            "page_numbers": [2],
            "text": "RAG combines a seq2seq generator with a dense Wikipedia retriever.",
        },
        {
            "file_name": "research paper2.pdf",
            "section_heading": "3.1 Overview",
            "page_numbers": [3],
            "text": "DPR trains a dual-encoder framework for dense passage retrieval.",
        },
        {
            "file_name": "research paper5.pdf",
            "section_heading": "3 Evaluation Strategies",
            "page_numbers": [2],
            "text": "Ragas defines reference-free metrics for faithfulness and relevance.",
        },
    ]

    def fake_ollama(prompt, **kwargs):
        if "Check whether the cited text supports" in prompt:
            return "The bullet matches the cited text.\n\nVERDICT: SUPPORTED"
        if "ONLY research paper1.pdf" in prompt:
            return "- Combines a seq2seq generator with a dense Wikipedia retriever [1]."
        if "ONLY research paper2.pdf" in prompt:
            return "- Trains a dual-encoder framework for dense passage retrieval [2]."
        if "ONLY research paper5.pdf" in prompt:
            return "- Defines reference-free metrics for faithfulness and relevance [3]."
        raise AssertionError(f"Unexpected prompt: {prompt[:120]}")

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        result = generate_answer(
            "Compare the methodologies of all uploaded research papers.",
            top_k=3,
            retrieved_chunks=chunks,
        )

    assert result["verification_status"] == "verified"
    assert [s["citation_id"] for s in result["sources"]] == [1, 2, 3]
    assert "**research paper1.pdf:**" in result["answer"]
    assert "**research paper2.pdf:**" in result["answer"]
    assert "**research paper5.pdf:**" in result["answer"]


def test_all_projects_aims_routes_to_per_document_synthesis():
    chunks = [
        {
            "file_name": "firstreview2.docx",
            "section_heading": "ABSTRACT",
            "text": "Aims to build a context-aware RAG system with dynamic chunking.",
        },
        {
            "file_name": "research paper1.pdf",
            "section_heading": "Abstract",
            "text": "Introduces RAG models combining parametric and non-parametric memory.",
        },
        {
            "file_name": "research paper5.pdf",
            "section_heading": "Abstract",
            "text": "Introduces Ragas for reference-free evaluation of RAG pipelines.",
        },
    ]
    seen_prompts = []

    def fake_ollama(prompt, **kwargs):
        seen_prompts.append(prompt)
        if "Check whether the cited text supports" in prompt:
            return "Faithful.\n\nVERDICT: SUPPORTED"
        if "ONLY firstreview2.docx" in prompt:
            return "- Aims to build a context-aware RAG system with dynamic chunking [1]."
        if "ONLY research paper1.pdf" in prompt:
            return "- Introduces RAG models combining parametric and non-parametric memory [2]."
        if "ONLY research paper5.pdf" in prompt:
            return "- Introduces Ragas for reference-free evaluation of RAG pipelines [3]."
        raise AssertionError(f"Unexpected prompt: {prompt[:120]}")

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        result = generate_answer(
            "Give the aims of the all projects",
            top_k=3,
            retrieved_chunks=chunks,
        )

    assert result["verification_status"] == "verified"
    assert [s["citation_id"] for s in result["sources"]] == [1, 2, 3]
    assert "**firstreview2.docx:**" in result["answer"]
    assert "**research paper1.pdf:**" in result["answer"]
    assert "**research paper5.pdf:**" in result["answer"]
    assert "[1, 2, 3]" not in result["answer"]


def test_verifier_warns_against_cross_file_over_citation():
    from src.generation.answer_generator import _verify_citation_support

    sources = [
        {"citation_id": 1, "file_name": "a.pdf", "text": "System A uses dynamic chunking."},
        {"citation_id": 2, "file_name": "b.pdf", "text": "System B evaluates RAG pipelines."},
    ]
    captured = []

    def fake_ollama(prompt, **kwargs):
        captured.append(prompt)
        return "Dynamic chunking is only in a.pdf.\n\nVERDICT: UNSUPPORTED"

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        ok = _verify_citation_support(
            "System A uses dynamic chunking [1, 2].",
            sources,
        )

    assert ok is False
    assert "multiple different files are cited together" in captured[0]


def test_partial_verification_reports_fallback_files():
    chunks = [
        {"file_name": "a.pdf", "section_heading": "Abstract", "text": "System A introduces dynamic chunking."},
        {"file_name": "b.pdf", "section_heading": "Abstract", "text": "System B evaluates RAG pipelines."},
        {"file_name": "c.pdf", "section_heading": "Abstract", "text": "System C trains reflection tokens."},
    ]

    def fake_ollama(prompt, **kwargs):
        if "ONLY b.pdf" in prompt:
            return "- System B invents unverified metrics [2]."
        if "Check whether the cited text supports" in prompt:
            if "b.pdf" in prompt or "unverified" in prompt:
                return "Not supported.\n\nVERDICT: UNSUPPORTED"
            return "Faithful.\n\nVERDICT: SUPPORTED"
        if "ONLY a.pdf" in prompt:
            return "- System A introduces dynamic chunking [1]."
        if "ONLY c.pdf" in prompt:
            return "- System C trains reflection tokens [3]."
        return "- System B invents unverified metrics [2]."

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        result = generate_answer(
            "Give the aims of all projects",
            top_k=3,
            retrieved_chunks=chunks,
        )

    assert result["generation_status"] == "partial_verification"
    assert result["fallback_files"] == ["b.pdf"]
    assert "System B evaluates RAG pipelines." in result["answer"]


def test_verifier_rejects_ungrounded_acronym_expansion():
    from src.generation.answer_generator import _verify_citation_support

    sources = [
        {
            "citation_id": 1,
            "file_name": "varun.pdf",
            "text": "My self B.varun . Now i am pursuring 2nd year btech in srkr bhimavaram.",
        }
    ]
    feedback = []
    with patch("src.generation.answer_generator._call_ollama") as mock_llm:
        ok = _verify_citation_support(
            "Varun studies at Sri Krishna Bhimavaram [1].",
            sources,
            feedback=feedback,
            question="where he studies",
        )
    assert ok is False
    mock_llm.assert_not_called()
    assert "Sri" in feedback[0] and "Krishna" in feedback[0]


def test_verifier_catches_misspelled_proper_noun_after_colon():
    from src.generation.answer_generator import _verify_citation_support

    sources = [
        {
            "citation_id": 1,
            "file_name": "varun.pdf",
            "text": "Prefered Location\nMUNGANDA BHIMAVARAM",
        }
    ]
    feedback = []
    with patch("src.generation.answer_generator._call_ollama") as mock_llm:
        ok = _verify_citation_support(
            "- Location: Mungaonda Bhimavaram [1]",
            sources,
            feedback=feedback,
            question="what it describes",
        )
    assert ok is False
    mock_llm.assert_not_called()
    assert "Mungaonda" in feedback[0]


def test_verifier_rechecks_when_model_falsely_claims_quoted_text_missing():
    from src.generation.answer_generator import _verify_citation_support

    sources = [
        {
            "citation_id": 1,
            "file_name": "varun.pdf",
            "text": "Skills\n\nJAVA DEVELOPER, Software development",
        }
    ]
    responses = [
        'The profession "JAVA DEVELOPER" is not mentioned in the cited text.\n\nVERDICT: UNSUPPORTED',
        "JAVA DEVELOPER is explicitly listed under Skills.\n\nVERDICT: SUPPORTED",
    ]
    with patch("src.generation.answer_generator._call_ollama", side_effect=responses) as mock_llm:
        ok = _verify_citation_support(
            "His skills include JAVA DEVELOPER and Software development [1].",
            sources,
            question="what are his skills",
        )
    assert ok is True
    assert mock_llm.call_count == 2


def test_field_excerpt_extracts_labeled_field_on_unlabeled_chunk():
    from src.generation.answer_generator import _field_excerpt

    sources = [
        {
            "citation_id": 1,
            "file_name": "varun.pdf",
            "section_heading": None,
            "text": "About Me\n\nStudent in srkr bhimavaram.\n\nSkills\n\nJAVA DEVELOPER, Software development\n\nCopyright © 2020-2021 AICTE.",
        }
    ]
    result = _field_excerpt("what are his skills", sources, "llama3.2:3b")
    assert result is not None
    assert "JAVA DEVELOPER" in result["answer"]
    assert "Software development" in result["answer"]
    assert "[1]" in result["answer"]

    study_res = _field_excerpt(
        "where he studies",
        [
            {
                "citation_id": 1,
                "file_name": "varun.pdf",
                "section_heading": None,
                "text": "About Me\n\nMy self B.varun . Now i am pursuring 2nd year btech in srkr bhimavaram.\n\nSkills\n\nJAVA DEVELOPER",
            }
        ],
        "llama3.2:3b",
    )
    assert study_res is not None
    assert "srkr bhimavaram" in study_res["answer"].casefold()
    assert "sri krishna" not in study_res["answer"].casefold()
    assert "srikakulam" not in study_res["answer"].casefold()


def test_verifier_rejects_mismatched_filename_citation():
    from src.generation.answer_generator import _verify_citation_support

    sources = [
        {"citation_id": 6, "file_name": "research paper5.pdf", "text": "Ragas evaluates RAG pipelines."},
        {"citation_id": 7, "file_name": "research paper6.pdf", "text": "SELF-RAG controls critique types."},
    ]
    feedback = []
    with patch("src.generation.answer_generator._call_ollama") as mock_llm:
        ok = _verify_citation_support(
            "Research paper6.pdf proposes a framework for controlling critique types [6, 7].",
            sources,
            feedback=feedback,
        )
    assert ok is False
    mock_llm.assert_not_called()
    assert "[6] (research paper5.pdf)" in feedback[0]


def test_multi_doc_comparison_skips_irrelevant_documents():
    chunks = [
        {"file_name": "research paper1.pdf", "section_heading": "Abstract", "text": "RAG combines parametric and non-parametric memory."},
        {"file_name": "research paper2.pdf", "section_heading": "Abstract", "text": "DPR learns dense passage embeddings."},
        {"file_name": "varun.pdf", "section_heading": None, "text": "Profile of Student Edit (./edit_profile_user.php) || < Share | men avatar"},
    ]

    def fake_ollama(prompt, **kwargs):
        if "ONLY varun.pdf" in prompt:
            return "NOT_RELEVANT"
        if "ONLY research paper1.pdf" in prompt:
            return "- Combines parametric and non-parametric memory [1]."
        if "ONLY research paper2.pdf" in prompt:
            return "- Learns dense passage embeddings [2]."
        if "Check whether the cited text supports" in prompt:
            return "Faithful.\n\nVERDICT: SUPPORTED"
        return "- Both research paper1.pdf and research paper2.pdf use retrieval [1, 2]."

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        result = generate_answer(
            "Compare the objectives of all uploaded research papers.",
            top_k=3,
            retrieved_chunks=chunks,
        )

    assert result["verification_status"] == "verified"
    assert result["skipped_files"] == ["varun.pdf"]
    assert "varun.pdf" not in result["answer"]
    assert [s["file_name"] for s in result["sources"]] == ["research paper1.pdf", "research paper2.pdf"]


def test_clean_excerpt_sentences_skips_html_chrome():
    from src.generation.answer_generator import _clean_excerpt_sentences

    raw = (
        "Profile of Student Edit (./edit_profile_user.php) || < Share | men avatar AICTE ID. "
        "We introduce a dual-encoder framework for dense passage retrieval."
    )
    cleaned = _clean_excerpt_sentences(raw, 4)
    assert cleaned == ["We introduce a dual-encoder framework for dense passage retrieval."]


def test_unrelated_chatgpt_questions_abstain_without_summarizing_rag_project():
    rag_doc = [
        {
            "file_name": "firstreview2.docx",
            "section_heading": "ABSTRACT",
            "page_numbers": [],
            "text": (
                "The proposed Context-Aware RAG System with Dynamic Document Chunking "
                "uses dense embeddings, BM25 lexical retrieval, and reranking."
            ),
        }
    ]
    for q in ("Give about ChatGPT", "give about chatgpt", "When was ChatGPT invented?"):
        with patch("src.generation.answer_generator._call_ollama") as mock_llm:
            result = generate_answer(q, top_k=3, retrieved_chunks=rag_doc)
        mock_llm.assert_not_called()
        assert result["answer"] == INSUFFICIENT_EVIDENCE
        assert result["answer_verified"] is False
        assert result["grounded"] is False
        assert result["verification_status"] == "abstained"
        assert any(s.casefold() == "chatgpt" for s in result["missing_subjects"])


def test_partial_comparison_with_missing_subject_acknowledges_limitation():
    rag_doc = [
        {
            "file_name": "firstreview2.docx",
            "section_heading": "METHODOLOGY",
            "page_numbers": [],
            "text": (
                "The proposed system performs hybrid retrieval using dense embeddings "
                "and BM25, followed by reranking and LLM-based grounded answer generation."
            ),
        }
    ]

    def fake_ollama(prompt, **kwargs):
        if "Check whether the cited text supports" in prompt:
            return "Faithful.\n\nVERDICT: SUPPORTED"
        return (
            "- ChatGPT and the proposed system differ in retrieval [1].\n"
            "- The proposed system performs hybrid retrieval using dense embeddings and BM25 [1]."
        )

    for q in ("How is ChatGPT different from this?", "is chatgpt differ from this"):
        with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
            result = generate_answer(q, top_k=3, retrieved_chunks=rag_doc)
        assert result["verification_status"] == "partial"
        assert result["generation_status"] == "partial_comparison"
        assert result["answer_verified"] is False
        assert result["grounded"] is True
        assert "hybrid retrieval" in result["answer"]
        assert "do not contain evidence about" in result["answer"]
        assert "chatgpt" in result["answer"].casefold()
        # Must NOT emit a fabricated comparison claim naming ChatGPT as a bullet fact.
        assert "ChatGPT and the proposed system differ" not in result["answer"]
        assert [s["file_name"] for s in result["sources"]] == ["firstreview2.docx"]


def test_single_part_coverage_verifier_runs_and_blocks_bypasses():
    from src.generation.answer_generator import _verify_question_coverage

    with patch("src.generation.answer_generator._call_ollama", return_value="INCOMPLETE") as mock_llm:
        assert _verify_question_coverage(
            "Give about something unrelated",
            "This project uses dynamic document chunking [1].",
            "llama3.2:3b",
            "http://127.0.0.1:11434",
        ) is False
    assert mock_llm.call_count == 1

    rag_doc = [
        {
            "file_name": "firstreview2.docx",
            "section_heading": "ABSTRACT",
            "text": "The proposed system uses dynamic document chunking and hybrid retrieval.",
        }
    ]

    def always_incomplete(prompt, **kwargs):
        if "VERDICT: COMPLETE" in prompt:
            return "INCOMPLETE"
        if "Check whether the cited text supports" in prompt:
            return "VERDICT: SUPPORTED"
        return "- The proposed system uses dynamic document chunking [1]."

    # Even though every factual claim IS supported, failed coverage must NOT
    # be marked Verified by the repair or fallback paths (nor dump an unrelated summary).
    with patch("src.generation.answer_generator._call_ollama", side_effect=always_incomplete):
        result = generate_answer(
            "What are the author's hobbies?",
            top_k=1,
            retrieved_chunks=rag_doc,
        )
    assert result["answer_verified"] is False
    assert result["grounded"] is False
    assert result["verification_status"] == "abstained"
    assert result["answer"] == INSUFFICIENT_EVIDENCE


def test_ungrounded_proper_noun_not_excused_by_question_text():
    from src.generation.answer_generator import _ungrounded_proper_nouns

    sources = [
        {
            "citation_id": 1,
            "file_name": "firstreview2.docx",
            "text": "The proposed system uses hybrid retrieval and reranking.",
        }
    ]
    missing = _ungrounded_proper_nouns(
        "The proposed system differs from ChatGPT in retrieval [1].",
        sources,
        question="is ChatGPT different from this",
    )
    assert "ChatGPT" in missing
    missing_cap = _ungrounded_proper_nouns(
        "The proposed system differs from Openai in retrieval [1].",
        sources,
        question="is Openai different from this",
    )
    assert "Openai" in missing_cap


def test_valid_project_questions_pass_with_citations():
    rag_doc = [
        {
            "file_name": "firstreview2.docx",
            "section_heading": "ABSTRACT",
            "text": (
                "The aim of this project is to design a Context-Aware RAG System "
                "using dense embeddings, BM25 lexical retrieval, and reranking."
            ),
        }
    ]

    def fake_ollama(prompt, **kwargs):
        if "VERDICT: COMPLETE" in prompt:
            return "COMPLETE"
        if "Check whether the cited text supports" in prompt:
            return "VERDICT: SUPPORTED"
        return "- The proposed project uses dense embeddings, BM25, and reranking [1]."

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        res = generate_answer(
            "Which technologies are proposed?",
            top_k=1,
            retrieved_chunks=rag_doc,
        )
    assert res["answer_verified"] is True
    assert res["verification_status"] == "verified"
    assert [s["file_name"] for s in res["sources"]] == ["firstreview2.docx"]


def test_multi_doc_conflict_prompt_requests_disagreement_with_citations():
    chunks = [
        {
            "file_name": "paper_a.pdf",
            "section_heading": "Results",
            "text": "Joint training achieves 45% accuracy on open QA.",
        },
        {
            "file_name": "paper_b.pdf",
            "section_heading": "Results",
            "text": "Pipeline training outperforms joint training with 50% accuracy.",
        },
        {
            "file_name": "paper_c.pdf",
            "section_heading": "Results",
            "text": "Dense retrieval outperforms BM25 by 10%.",
        },
    ]
    seen_synth_prompts = []

    def fake_ollama(prompt, **kwargs):
        if "conflicting claims/numbers" in prompt:
            seen_synth_prompts.append(prompt)
            return "- paper_a.pdf favors joint training (45%) while paper_b.pdf favors pipeline training (50%) [1, 2]."
        if "Check whether the cited text supports" in prompt:
            return "Faithful.\n\nVERDICT: SUPPORTED"
        if "ONLY paper_a.pdf" in prompt:
            return "- Joint training achieves 45% accuracy [1]."
        if "ONLY paper_b.pdf" in prompt:
            return "- Pipeline training outperforms joint training with 50% accuracy [2]."
        if "ONLY paper_c.pdf" in prompt:
            return "- Dense retrieval outperforms BM25 by 10% [3]."
        raise AssertionError(f"Unexpected prompt: {prompt[:120]}")

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        res = generate_answer(
            "Identify any conflicting findings across the uploaded papers.",
            top_k=3,
            retrieved_chunks=chunks,
        )
    assert res["verification_status"] == "verified"
    assert seen_synth_prompts and "conflicting" in seen_synth_prompts[0].casefold()
    assert "**Cross-document summary:**" in res["answer"]


def test_section_excerpts_never_substitutes_wrong_subject():
    from src.generation.answer_generator import _section_excerpts

    wrong_source = {
        "citation_id": 1,
        "file_name": "research paper6.pdf",
        "section_heading": "4.1 TASKS AND DATASETS",
        "text": "We conduct evaluations of SELF-RAG on PopQA and PubHealth.",
    }
    assert _section_excerpts(
        "What is Ragas and what dataset does it use?",
        [wrong_source],
        "llama3.2:3b",
    ) is None


def test_comma_and_according_to_unrelated_entities_abstain():
    rag_doc = [
        {
            "file_name": "firstreview2.docx",
            "section_heading": "ABSTRACT",
            "text": "The proposed Context-Aware RAG System uses dynamic document chunking and hybrid retrieval.",
        }
    ]
    for q in (
        "does our project contain any information according to chatgpt,google",
        "does our project contain any information according to chatgpt or google",
        "does our project contain chatgpt information",
        "what about google ai",
        "Who invented ChatGPT?",
        "What is Google Gemini?",
        "How does Netflix recommend movies?",
        "What is the capital of Japan?",
        "Who is the CEO of OpenAI?",
        "How does a smartphone work?",
        "What is quantum computing?",
        "How many planets are in the solar system?",
        "What is the weather today?",
        "Who invented the internet?",
        "When was Google Gemini launched?",
        "Who won the 2026 football World Cup?",
    ):
        with patch("src.generation.answer_generator._call_ollama") as mock_llm:
            result = generate_answer(q, top_k=3, retrieved_chunks=rag_doc)
        mock_llm.assert_not_called()
        assert result["verification_status"] == "abstained", f"Failed on: {q}"
        assert result["answer"] == INSUFFICIENT_EVIDENCE, f"Failed on: {q}"
        assert result["answer_verified"] is False


def test_same_as_and_better_than_comparisons_mark_partial_evidence():
    rag_doc = [
        {
            "file_name": "firstreview2.docx",
            "section_heading": "METHODOLOGY",
            "text": "The proposed system performs hybrid retrieval using dense embeddings and BM25, followed by reranking.",
        }
    ]

    def fake_ollama(prompt, **kwargs):
        if "Check whether the cited text supports" in prompt:
            return "Faithful.\n\nVERDICT: SUPPORTED"
        return "- The proposed system performs hybrid retrieval using dense embeddings and BM25 [1]."

    for q in (
        "google ai and our project are same",
        "Is ChatGPT the same as our project?",
        "How is our project different from Google Gemini?",
        "Is our project better than ChatGPT?",
    ):
        with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
            result = generate_answer(q, top_k=3, retrieved_chunks=rag_doc)
        assert result["verification_status"] == "partial", f"Failed on: {q}"
        assert result["generation_status"] == "partial_comparison", f"Failed on: {q}"
        assert result["answer_verified"] is False
        assert result["grounded"] is True
        assert result["missing_subjects"], f"Missing subjects empty on: {q}"


def test_extract_question_subjects_dedupes_hyphenated_entities():
    from src.generation.answer_generator import _extract_question_subjects

    subjs = _extract_question_subjects(
        "Compare our proposed system with Self-RAG and explain how Ragas could evaluate our system."
    )
    assert "Self-RAG" in subjs
    assert "Ragas" in subjs
    assert "Self" not in subjs
    assert "RAG" not in subjs
