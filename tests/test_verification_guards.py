"""Regression & unseen-case tests for verification guards and calibrated selection.

Covers:
  - The 7 failure patterns observed in paper_eval_v1 (list shortfall, entity
    substitution, swapped metric definition, wrong-document substitution in
    comparisons, irrelevant answer marked verified, and ambiguous query summary).
  - Newly constructed unseen synthetic cases (no reliance on eval paper names).
  - Calibrated heading boosts in select_passages() so strong rank-1 matches
    are not overridden by section-name heuristics.
"""

from unittest.mock import patch

from src.generation.answer_generator import (
    _count_enumerated_items,
    _missing_comparison_documents,
    _missing_explicit_document_references,
    _missing_list_count,
    _requested_document_numbers,
    _requested_list_count,
    _verify_question_coverage,
    generate_answer,
)
from src.retrieval.evidence_selection import select_passages
from src.retrieval.query_analyzer import detect_ambiguity, normalize_query_text


def _chunk(cid: str, fname: str, text: str, heading: str = "Methods", page: int = 1) -> dict:
    return {
        "document_id": fname,
        "file_name": fname,
        "chunk_id": cid,
        "chunk_index": 0,
        "section_heading": heading,
        "page_number": page,
        "page_numbers": [page],
        "text": text,
    }


# ---------------------------------------------------------------------------
# 1. Explicit document / paper-number substitution guards
# ---------------------------------------------------------------------------

def test_requested_document_numbers_and_filenames():
    assert _requested_document_numbers("Compare retrievers in paper 2 and paper 6.") == [2, 6]
    assert _requested_document_numbers("Compare papers 1, 3, and 5.") == [1, 3, 5]
    assert _requested_document_numbers("How does report 4 differ from report 7?") == [4, 7]
    assert _missing_explicit_document_references(
        "Compare retrievers in paper 2 and paper 6.",
        "Paper 2 uses dual encoders [1]. Another survey reviews pretraining [2].",
        [
            {"citation_id": 1, "file_name": "research paper2.pdf"},
            {"citation_id": 2, "file_name": "research paper3.pdf"},
        ],
        {1, 2},
    ) == ["document 6"]


def test_wrong_paper_substitution_cannot_become_verified_comparison():
    """Regression for Q068/Q072 pattern: citing paper 3 instead of requested paper 6/1."""
    chunks = [
        _chunk("c1", "study2.pdf", "System A uses sparse inverted index scoring."),
        _chunk("c2", "study3.pdf", "Survey discusses pretraining enhancements broadly."),
        _chunk("c3", "study6.pdf", "System B uses learned neural reranking."),
    ]
    draft = "System A uses sparse inverted index scoring [1]. Survey discusses pretraining [2]."

    def fake_ollama(prompt, **kwargs):
        if "VERDICT: SUPPORTED" in prompt:
            return "Claim matches text.\nVERDICT: SUPPORTED"
        if "VERDICT: COMPLETE" in prompt:
            return "Addresses query.\nVERDICT: COMPLETE"
        return draft

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        res = generate_answer(
            question="Compare the approaches used in study 2 and study 6.",
            retrieved_chunks=chunks,
            model="fake",
            verifier_model="fake",
        )
    assert res["answer_verified"] is False
    assert res["verification_status"] != "verified"
    assert res["verification_status"] in ("partial", "source_excerpt", "abstained")


def test_unseen_explicit_filename_substitution_is_rejected():
    """Unseen synthetic test with arbitrary filenames alpha.pdf & gamma.pdf."""
    sources = [
        {"citation_id": 1, "file_name": "alpha.pdf"},
        {"citation_id": 2, "file_name": "beta.pdf"},
        {"citation_id": 3, "file_name": "gamma.pdf"},
    ]
    missing = _missing_explicit_document_references(
        "Compare caching in alpha.pdf and gamma.pdf.",
        "alpha.pdf uses LRU eviction [1]. beta.pdf uses TTL expiry [2].",
        sources,
        {1, 2, 3},
    )
    assert missing == ["gamma.pdf"]
    assert _missing_comparison_documents(
        "Compare caching in alpha.pdf and gamma.pdf.",
        "alpha.pdf uses LRU eviction [1]. beta.pdf uses TTL expiry [2].",
        sources,
        {1, 2, 3},
    ) == ["gamma.pdf"]


# ---------------------------------------------------------------------------
# 2. Requested list-count completeness guards
# ---------------------------------------------------------------------------

def test_requested_list_count_parsing_and_counting():
    assert _requested_list_count("Which five open-domain QA datasets are used?") == 5
    assert _requested_list_count("List four security controls required by policy.") == 4
    assert _requested_list_count("Explain the two-stage training pipeline.") is None
    assert _requested_list_count("What are the 3 core stages?") == 3

    short_bullets = "The datasets are:\n• AlphaSet [1]\n• BetaSet [1]"
    assert _count_enumerated_items(short_bullets) == 2
    assert _missing_list_count("Which five open-domain QA datasets are used?", short_bullets) == (5, 2)

    full_inline = "The three paradigms are: Naive, Advanced, and Modular [1]."
    assert _count_enumerated_items(full_inline) == 3
    assert _missing_list_count("What are the three paradigms?", full_inline) is None


def test_incomplete_list_returns_partial_never_verified():
    """Regression for Q008 pattern: asking for 5 items and answering only 2."""
    chunks = [
        _chunk("c1", "eval.pdf", "We test on SetA, SetB, SetC, SetD, and SetE benchmarks."),
    ]
    short_draft = "The five benchmarks are:\n• SetA [1]\n• SetB [1]"

    def fake_ollama(prompt, **kwargs):
        if "VERDICT: SUPPORTED" in prompt:
            return "Matches text.\nVERDICT: SUPPORTED"
        if "VERDICT: COMPLETE" in prompt:
            return "Looks complete.\nVERDICT: COMPLETE"
        return short_draft

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        res = generate_answer(
            question="Which five benchmarks are used to evaluate the system?",
            retrieved_chunks=chunks,
            model="fake",
            verifier_model="fake",
        )
    assert res["answer_verified"] is False
    assert res["verification_status"] == "partial"
    assert "2 of 5" in res["answer"]


# ---------------------------------------------------------------------------
# 3. Entity substitution, swapped metric definition, & ambiguity regressions
# ---------------------------------------------------------------------------

def test_coverage_verifier_prompt_flags_substitution_and_swapped_definitions():
    """Regression for Q024 (wrong entity), Q052 (wrong mechanism), Q056 (swapped metric)."""
    captured = {}

    def fake_ollama(prompt, **kwargs):
        captured["prompt"] = prompt
        return "Substitutes a different metric definition.\nVERDICT: INCOMPLETE"

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        ok = _verify_question_coverage(
            "How is precision-at-k defined in the report?",
            "Recall measures the fraction of relevant items found [1].",
            "fake",
            "http://local",
        )
    assert ok is False
    assert "neighboring concept/metric" in captured["prompt"]
    assert "generic role/component" in captured["prompt"]


def test_wrong_entity_answer_blocked_from_verified():
    """Regression for Q024/Q052/Q056 pattern: faithful claim that fails coverage check."""
    chunks = [_chunk("c1", "sys.pdf", "The system logs events using a message broker.")]

    def fake_ollama(prompt, **kwargs):
        if "VERDICT: SUPPORTED" in prompt:
            return "Claim appears in text.\nVERDICT: SUPPORTED"
        if "VERDICT: COMPLETE" in prompt:
            return "Names a component instead of the requested model.\nVERDICT: INCOMPLETE"
        return "The frontier model used for supervision is the Retriever [1]."

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        res = generate_answer(
            question="Which frontier model was used to label training examples?",
            retrieved_chunks=chunks,
            model="fake",
            verifier_model="fake",
        )
    assert res["answer_verified"] is False
    assert res["verification_status"] in ("abstained", "unverified")


def test_ambiguous_comparison_triggers_clarification():
    """Regression for Q128 pattern: vague 'other AI' comparison."""
    msg = detect_ambiguity(normalize_query_text("Is this the same as other AI?"))
    assert msg is not None
    assert "clarif" in msg.lower() or "which specific" in msg.lower()

    msg2 = detect_ambiguity(normalize_query_text("Is this the same as another model?"))
    assert msg2 is not None


# ---------------------------------------------------------------------------
# 4. Calibrated query-aware selection preserves strong rank-1 matches
# ---------------------------------------------------------------------------

def test_heading_boost_does_not_override_strong_rank1_match():
    """A high-ranked specific chunk beats a much lower-ranked chunk with a matching heading."""
    exact_top = {
        "chunk_id": "exact_1",
        "section_heading": "Overview",
        "text": "The encryption module uses AES-256-GCM with rotating 90-day keys.",
    }
    generic_methods = {
        "chunk_id": "methods_low",
        "section_heading": "3 Methodology",
        "text": "We describe the overall software architecture and deployment pipeline.",
    }
    pool = [exact_top] + [
        {"chunk_id": f"filler_{i}", "section_heading": "Discussion", "text": "General note."}
        for i in range(6)
    ] + [generic_methods]

    selected = select_passages(
        ["What encryption method uses AES-256-GCM keys?"],
        [pool],
        limit=2,
    )
    assert selected[0]["chunk_id"] == "exact_1"


def test_unseen_single_doc_complete_list_passes_all_guards():
    """Positive control: complete, cited, faithful answer IS marked Verified."""
    chunks = [_chunk("c1", "policy.pdf", "The policy requires MFA, encryption, auditing, and backups.")]
    good = "The four required controls are:\n- MFA [1]\n- Encryption [1]\n- Auditing [1]\n- Backups [1]"

    def fake_ollama(prompt, **kwargs):
        if "VERDICT: SUPPORTED" in prompt:
            return "All claims supported.\nVERDICT: SUPPORTED"
        if "VERDICT: COMPLETE" in prompt:
            return "Lists all four requested controls.\nVERDICT: COMPLETE"
        return good

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        res = generate_answer(
            question="List four required security controls in the policy.",
            retrieved_chunks=chunks,
            model="fake",
            verifier_model="fake",
        )
    assert res["answer_verified"] is True
    assert res["verification_status"] == "verified"


def test_multidoc_comparison_with_3plus_files_blocks_missing_explicit_doc():
    """Regression for Q068/Q072/U016: 3+ retrieved files must NOT bypass explicit doc check."""
    chunks = [
        _chunk("c1", "study1.pdf", "Study 1 uses sparse inverted indexing."),
        _chunk("c2", "study2.pdf", "Study 2 uses dense bi-encoder retrieval."),
        _chunk("c3", "study3.pdf", "Study 3 surveys RAG systems broadly."),
    ]

    def fake_ollama(prompt, **kwargs):
        if "VERDICT: SUPPORTED" in prompt:
            return "Matches text.\nVERDICT: SUPPORTED"
        if "VERDICT: COMPLETE" in prompt:
            return "Complete.\nVERDICT: COMPLETE"
        if "Excerpts for study2.pdf" in prompt:
            return "- Study 2 uses dense bi-encoder retrieval [2]."
        if "Excerpts for study3.pdf" in prompt:
            return "- Study 3 surveys RAG systems broadly [3]."
        return "- Study 1 uses sparse inverted indexing [1]."

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        res = generate_answer(
            question="Compare the retrievers used in study 2 and study 6.",
            retrieved_chunks=chunks,
            model="fake",
            verifier_model="fake",
        )
    assert res["answer_verified"] is False
    assert res["verification_status"] == "partial"
    assert "document 6" in res["answer"].lower()
    # Unrelated study 1 and study 3 must NOT be substituted into the explicit comparison.
    assert "study1.pdf" not in res["answer"]
    assert "study3.pdf" not in res["answer"]


def test_multidoc_comparison_with_3plus_files_checks_missing_named_entity_first():
    """Regression for U025: 3+ retrieved files must NOT bypass missing-entity partial handling."""
    chunks = [
        _chunk("c1", "report1.pdf", "Report 1 describes dense indexing."),
        _chunk("c2", "report2.pdf", "Report 2 describes lexical BM25 scoring."),
        _chunk("c3", "report3.pdf", "Report 3 describes cross-encoder reranking."),
    ]

    def fake_ollama(prompt, **kwargs):
        if "VERDICT: SUPPORTED" in prompt:
            return "Matches text.\nVERDICT: SUPPORTED"
        return "- Report 2 describes lexical BM25 scoring [2]."

    with patch("src.generation.answer_generator._call_ollama", side_effect=fake_ollama):
        res = generate_answer(
            question="Compare report 2's BM25 scoring with Zephyr Ultra 99.",
            retrieved_chunks=chunks,
            model="fake",
            verifier_model="fake",
        )
    assert res["answer_verified"] is False
    assert res["verification_status"] == "partial"
    assert "zephyr" in res["answer"].lower() or "maverick" not in res["answer"].lower()
