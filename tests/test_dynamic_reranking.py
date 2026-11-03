from tests.test_dynamic_reranking_25 import is_relevant
from src.retrieval.reranker import rerank_candidates


def test_reranker_keeps_all_candidates():
    candidates = [
        {"text": "alpha beta", "context_text": "alpha beta", "faiss_score": 0.8},
        {"text": "beta gamma", "context_text": "beta gamma", "faiss_score": 0.7},
    ]

    result = rerank_candidates("alpha", candidates)

    assert len(result) == len(candidates)
    assert all("bm25_score" in item for item in result)


def test_reranker_returns_relevant_candidate_first():
    candidates = [
        {"text": "weather and clouds", "context_text": "weather and clouds", "faiss_score": 0.8},
        {"text": "faithfulness checks whether an answer is supported by evidence", "context_text": "Section: Evaluation Metrics\nfaithfulness checks whether an answer is supported by evidence", "faiss_score": 0.2},
    ]

    result = rerank_candidates("What is answer faithfulness?", candidates)

    assert "faithfulness" in result[0]["text"].lower()


def test_evidence_matcher_normalizes_case_and_whitespace():
    question = {
        "evidence_phrases": [
            "faithfulness checks whether an answer is supported by evidence"
        ]
    }
    candidate = {
        "text": "Faithfulness checks whether an answer is\nsupported by evidence."
    }

    assert is_relevant(candidate, question)
