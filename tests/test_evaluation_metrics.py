
"""Unit tests for retrieval evaluation metrics."""

import pytest

from src.evaluation import (
    mean_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k():
    retrieved = ["a.pdf", "b.txt", "a.pdf"]
    relevant = ["a.pdf", "c.pdf"]

    assert recall_at_k(retrieved, relevant, 3) == 0.5


def test_recall_at_k_respects_cutoff():
    assert recall_at_k(
        ["irrelevant.txt", "relevant.pdf"],
        ["relevant.pdf"],
        1,
    ) == 0.0


def test_recall_with_no_relevant_files():
    assert recall_at_k(["a.pdf"], [], 3) == 0.0


def test_recall_rejects_invalid_k():
    with pytest.raises(ValueError):
        recall_at_k(["a.pdf"], ["a.pdf"], 0)


def test_reciprocal_rank_first_result():
    assert reciprocal_rank(
        ["a.pdf", "b.pdf"],
        ["a.pdf"],
    ) == 1.0


def test_reciprocal_rank_second_result():
    assert reciprocal_rank(
        ["irrelevant.pdf", "relevant.pdf"],
        ["relevant.pdf"],
    ) == 0.5


def test_reciprocal_rank_when_no_match():
    assert reciprocal_rank(
        ["a.pdf", "b.pdf"],
        ["c.pdf"],
    ) == 0.0


def test_mrr_across_multiple_queries():
    rankings = [
        ["a.pdf", "b.pdf"],
        ["x.pdf", "c.pdf"],
    ]
    relevant_sets = [
        ["a.pdf"],
        ["c.pdf"],
    ]

    # Reciprocal ranks: 1.0 and 0.5; mean = 0.75
    assert mean_reciprocal_rank(rankings, relevant_sets) == 0.75


def test_mrr_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        mean_reciprocal_rank(
            [["a.pdf"]],
            [["a.pdf"], ["b.pdf"]],
        )


def test_mrr_for_empty_input():
    assert mean_reciprocal_rank([], []) == 0.0
