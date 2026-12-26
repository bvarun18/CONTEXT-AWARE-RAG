
import json
from pathlib import Path

import numpy as np

from src.ingestion.vector_index import _get_embedding_model, MODEL_NAME
from src.retrieval.retriever import retrieve


QUESTIONS_PATH = Path("data/evaluation/questions.json")
METADATA_PATH = Path("data/processed/chunks_faiss_metadata.json")

OUTPUT_PATH = Path(
    "data/evaluation/results/answer_quality_context_expansion/"
    "all_questions_neighbor_diagnostic.json"
)

THRESHOLD = 0.35
CANDIDATE_K = 10
FINAL_K = 5


def main():
    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        questions = json.load(f)

    with METADATA_PATH.open(encoding="utf-8") as f:
        chunks = json.load(f)

    chunks_by_id = {c["chunk_id"]: c for c in chunks}

    model = _get_embedding_model(MODEL_NAME)

    results = []

    for question_data in questions:
        question_id = question_data["id"]
        query = question_data["question"]

        print(f"\nProcessing {question_id}: {query}")

        selected = retrieve(
            query=query,
            candidate_k=CANDIDATE_K,
            final_k=FINAL_K,
            hybrid_search=True,
            use_cross_encoder=True,
            expand_context=False,
        )

        selected_ids = {
            item["chunk_id"] for item in selected
        }

        query_embedding = model.encode(
            [query],
            normalize_embeddings=True,
        )[0]

        neighbor_candidates = {}

        for selected_chunk in selected:
            source = chunks_by_id.get(selected_chunk["chunk_id"])

            if source is None:
                continue

            document_id = source["document_id"]
            chunk_index = source["chunk_index"]

            for neighbor in chunks:
                if neighbor["document_id"] != document_id:
                    continue

                if abs(neighbor["chunk_index"] - chunk_index) != 1:
                    continue

                neighbor_id = neighbor["chunk_id"]

                if neighbor_id in neighbor_candidates:
                    continue

                neighbor_candidates[neighbor_id] = {
                    "chunk": neighbor,
                    "already_selected": neighbor_id in selected_ids,
                }

        neighbor_texts = [
            item["chunk"]["text"]
            for item in neighbor_candidates.values()
        ]

        if neighbor_texts:
            embeddings = model.encode(
                neighbor_texts,
                normalize_embeddings=True,
            )

            neighbor_scores = np.dot(
                embeddings,
                query_embedding,
            )
        else:
            neighbor_scores = []

        neighbor_details = []

        for (neighbor_id, item), score in zip(
            neighbor_candidates.items(),
            neighbor_scores,
        ):
            chunk = item["chunk"]
            similarity = float(score)

            accepted = (
                similarity >= THRESHOLD
                and not item["already_selected"]
            )

            neighbor_details.append({
                "chunk_id": neighbor_id,
                "file_name": chunk["file_name"],
                "document_id": chunk["document_id"],
                "chunk_index": chunk["chunk_index"],
                "section_heading": chunk.get("section_heading"),
                "similarity": round(similarity, 4),
                "already_selected": item["already_selected"],
                "passes_threshold": similarity >= THRESHOLD,
                "accepted_as_additional_context": accepted,
            })

        accepted_count = sum(
            item["accepted_as_additional_context"]
            for item in neighbor_details
        )

        result = {
            "question_id": question_id,
            "question": query,
            "answerable": question_data.get("answerable"),
            "selected_chunk_count": len(selected),
            "selected_chunk_ids": list(selected_ids),
            "neighbor_candidate_count": len(neighbor_details),
            "accepted_neighbor_count": accepted_count,
            "rejected_neighbor_count": (
                len(neighbor_details) - accepted_count
            ),
            "neighbors": neighbor_details,
        }

        results.append(result)

        print(
            f"Selected: {len(selected)} | "
            f"Neighbors: {len(neighbor_details)} | "
            f"Accepted: {accepted_count}"
        )

        # Save progress after each question.
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

        with OUTPUT_PATH.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    summary = {
        "total_questions": len(results),
        "total_neighbor_candidates": sum(
            r["neighbor_candidate_count"] for r in results
        ),
        "total_accepted_neighbors": sum(
            r["accepted_neighbor_count"] for r in results
        ),
        "total_rejected_neighbors": sum(
            r["rejected_neighbor_count"] for r in results
        ),
        "similarity_threshold": THRESHOLD,
        "results": results,
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n========== FINAL SUMMARY ==========")
    print("Questions:", summary["total_questions"])
    print("Neighbor candidates:", summary["total_neighbor_candidates"])
    print("Accepted:", summary["total_accepted_neighbors"])
    print("Rejected:", summary["total_rejected_neighbors"])
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
