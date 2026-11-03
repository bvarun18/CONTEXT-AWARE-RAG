
"""Document-level retrieval evaluation metrics."""

from collections.abc import Sequence


def _unique_in_order(items: Sequence[str]) -> list[str]:
    """Remove duplicates while preserving ranking order."""
    return list(dict.fromkeys(items))


def recall_at_k(
    retrieved_files: Sequence[str],
    relevant_files: Sequence[str],
    k: int,
) -> float:
    """Recall among the first k unique retrieved documents."""
    if k < 1:
        raise ValueError("k must be at least 1.")

    relevant = set(relevant_files)
    if not relevant:
        return 0.0

    unique_retrieved = _unique_in_order(retrieved_files)
    top_k_documents = set(unique_retrieved[:k])

    return len(top_k_documents & relevant) / len(relevant)


def reciprocal_rank(
    retrieved_files: Sequence[str],
    relevant_files: Sequence[str],
) -> float:
    """Reciprocal rank using unique documents."""
    relevant = set(relevant_files)
    if not relevant:
        return 0.0

    for rank, file_name in enumerate(
        _unique_in_order(retrieved_files), start=1
    ):
        if file_name in relevant:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(
    rankings: Sequence[Sequence[str]],
    relevant_sets: Sequence[Sequence[str]],
) -> float:
    """Calculate mean reciprocal rank across queries."""
    if len(rankings) != len(relevant_sets):
        raise ValueError(
            "rankings and relevant_sets must have the same length."
        )

    if not rankings:
        return 0.0

    scores = [
        reciprocal_rank(ranking, relevant)
        for ranking, relevant in zip(rankings, relevant_sets)
    ]

    return sum(scores) / len(scores)
