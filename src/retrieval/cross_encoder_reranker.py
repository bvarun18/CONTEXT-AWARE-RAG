
"""Cross-encoder reranking for research-paper retrieval."""

from typing import Any

from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_models: dict[str, CrossEncoder] = {}


def load_cross_encoder(
    model_name: str = MODEL_NAME,
) -> CrossEncoder:
    """Load and cache the cross-encoder model keyed by model name."""
    if model_name not in _models:
        try:
            _models[model_name] = CrossEncoder(
                model_name,
                max_length=512,
                local_files_only=True,
            )
        except Exception:
            _models[model_name] = CrossEncoder(
                model_name,
                max_length=512,
            )

    return _models[model_name]


def rerank_with_cross_encoder(
    query: str,
    candidates: list[dict[str, Any]],
    model_name: str = MODEL_NAME,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """
    Rerank candidates by jointly scoring the query and each passage.

    Original candidate metadata is preserved.
    Higher cross-encoder scores indicate greater relevance.
    """
    if not candidates:
        return []

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must not be empty.")

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    passages = [
        str(
            candidate.get("context_text")
            or candidate.get("text")
            or ""
        )
        for candidate in candidates
    ]

    pairs = [
        (query, passage)
        for passage in passages
    ]

    model = load_cross_encoder(model_name)

    scores = model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
    )

    scored_candidates = []

    for original_rank, (candidate, score) in enumerate(
        zip(candidates, scores),
        start=1,
    ):
        scored_candidates.append({
            **candidate,
            "cross_encoder_score": float(score),
            "original_rerank_rank": original_rank,
        })

    scored_candidates.sort(
        key=lambda item: (
            -item["cross_encoder_score"],
            item["original_rerank_rank"],
        )
    )

    return scored_candidates
