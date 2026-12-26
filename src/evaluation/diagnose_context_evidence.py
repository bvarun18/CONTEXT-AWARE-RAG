"""Diagnose whether context-expanded chunks survive evidence selection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.generation.answer_generator import (
    DEFAULT_OLLAMA_URL,
    DEFAULT_VERIFIER_MODEL,
)
from src.generation.evidence_selector import select_relevant_evidence
from src.retrieval import retrieve


ROOT = Path(__file__).resolve().parents[2]

INDEX_PATH = ROOT / "data/processed/chunks_faiss.index"
METADATA_PATH = ROOT / "data/processed/chunks_faiss_metadata.json"

OUTPUT_PATH = (
    ROOT
    / "data/evaluation/results/answer_quality_context_expansion"
    / "context_evidence_diagnostic.json"
)

QUESTION_IDS = {"Q01", "Q05"}

CANDIDATE_K = 10
FINAL_K = 5
CONTEXT_NEIGHBORS = 1
SIMILARITY_THRESHOLD = 0.35


def get_chunk_id(chunk: dict[str, Any]) -> str:
    return str(
        chunk.get("chunk_id")
        or chunk.get("record_id")
        or ""
    )


def describe_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": get_chunk_id(chunk),
            "file_name": chunk.get("file_name", "Unknown source"),
            "section": (
                chunk.get("section_headings")
                or chunk.get("section_heading")
            ),
            "context_similarity_score": chunk.get(
                "context_similarity_score"
            ),
            "retrieval_methods": chunk.get("retrieval_methods"),
            "text_words": len(
                str(
                    chunk.get("text")
                    or chunk.get("context_text")
                    or ""
                ).split()
            ),
        }
        for chunk in chunks
    ]


def select_evidence(
    question: str,
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not candidates:
        return []

    return select_relevant_evidence(
        question=question,
        candidates=candidates,
        model=DEFAULT_VERIFIER_MODEL,
        ollama_url=DEFAULT_OLLAMA_URL,
    )


def main() -> None:
    dataset_path = ROOT / "data/evaluation/questions.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    questions = [
        item for item in dataset
        if item["id"] in QUESTION_IDS
    ]

    if {item["id"] for item in questions} != QUESTION_IDS:
        raise ValueError("Could not find all requested question IDs.")

    all_results = []

    for item in questions:
        question_id = item["id"]
        question = item["question"]

        print("\n" + "=" * 65)
        print(f"{question_id}: {question}")
        print("=" * 65)

        baseline_candidates = retrieve(
            question,
            index_path=str(INDEX_PATH),
            metadata_path=str(METADATA_PATH),
            candidate_k=CANDIDATE_K,
            final_k=FINAL_K,
            hybrid_search=True,
            use_cross_encoder=True,
            expand_context=False,
        )

        expanded_candidates = retrieve(
            question,
            index_path=str(INDEX_PATH),
            metadata_path=str(METADATA_PATH),
            candidate_k=CANDIDATE_K,
            final_k=FINAL_K,
            hybrid_search=True,
            use_cross_encoder=True,
            expand_context=True,
            context_neighbors=CONTEXT_NEIGHBORS,
            context_same_section_only=False,
            context_similarity_threshold=SIMILARITY_THRESHOLD,
        )

        baseline_ids = {
            get_chunk_id(chunk)
            for chunk in baseline_candidates
        }
        expanded_ids = {
            get_chunk_id(chunk)
            for chunk in expanded_candidates
        }

        added_ids = expanded_ids - baseline_ids

        baseline_selected = select_evidence(
            question,
            baseline_candidates,
        )

        expanded_selected = select_evidence(
            question,
            expanded_candidates,
        )

        baseline_selected_ids = {
            get_chunk_id(chunk)
            for chunk in baseline_selected
        }
        expanded_selected_ids = {
            get_chunk_id(chunk)
            for chunk in expanded_selected
        }

        retained_added_ids = added_ids & expanded_selected_ids

        result = {
            "question_id": question_id,
            "question": question,
            "baseline": {
                "candidate_count": len(baseline_candidates),
                "candidates": describe_chunks(baseline_candidates),
                "selected_count": len(baseline_selected),
                "selected": describe_chunks(baseline_selected),
            },
            "expanded": {
                "candidate_count": len(expanded_candidates),
                "candidates": describe_chunks(expanded_candidates),
                "selected_count": len(expanded_selected),
                "selected": describe_chunks(expanded_selected),
            },
            "comparison": {
                "additional_candidate_count": len(added_ids),
                "additional_candidate_ids": sorted(added_ids),
                "additional_chunks_retained_by_selector": len(
                    retained_added_ids
                ),
                "retained_additional_chunk_ids": sorted(
                    retained_added_ids
                ),
                "selected_evidence_unchanged": (
                    baseline_selected_ids == expanded_selected_ids
                ),
            },
        }

        all_results.append(result)

        print(f"Baseline candidates: {len(baseline_candidates)}")
        print(f"Expanded candidates: {len(expanded_candidates)}")
        print(f"Additional candidates: {len(added_ids)}")
        print(f"Baseline selected: {len(baseline_selected)}")
        print(f"Expanded selected: {len(expanded_selected)}")
        print(
            "Additional chunks retained by selector:",
            len(retained_added_ids),
        )
        print(
            "Selected evidence unchanged:",
            result["comparison"]["selected_evidence_unchanged"],
        )

        if added_ids:
            print("\nAdditional candidate details:")
            for chunk in expanded_candidates:
                if get_chunk_id(chunk) in added_ids:
                    print(
                        get_chunk_id(chunk),
                        chunk.get("file_name"),
                        chunk.get("section_headings")
                        or chunk.get("section_heading"),
                    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nDiagnostic saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()