
"""Diagnostic experiment: modest boost for matching section headings."""

import json
import re
from pathlib import Path

from src.evaluation import mean_reciprocal_rank, recall_at_k
from src.evaluation.run_evaluation import (
    K,
    RETRIEVAL_DEPTH,
    STRATEGIES,
    load_dataset,
    unique_in_order,
)
from src.retrieval import retrieve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STOPWORDS = {
    "what", "is", "the", "of", "a", "an", "and", "to",
    "why", "how", "can", "does", "do", "for", "in", "on",
}


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.casefold())) - STOPWORDS


def heading_from_context(item):
    context = item.get("context_text", "")
    match = re.search(
        r"(?im)^\s*Section:\s*(.+?)\s*$",
        context,
    )
    return match.group(1).strip() if match else ""


def rerank_with_heading_boost(query, chunks, boost=0.05):
    query_tokens = tokens(query)
    scored = []

    for original_rank, item in enumerate(chunks, start=1):
        heading = heading_from_context(item)
        heading_tokens = tokens(heading)
        matched = bool(query_tokens & heading_tokens)

        # Keep the boost small and deterministic; preserve original order on ties.
        score = float(item.get("faiss_score", 0.0))
        score += boost if matched else 0.0

        scored.append((score, original_rank, item, heading, matched))

    scored.sort(key=lambda row: (-row[0], row[1]))
    return [
        {
            **item,
            "experiment_score": score,
            "matched_heading": heading,
            "heading_match": matched,
        }
        for score, _, item, heading, matched in scored
    ]


def evaluate(config, dataset, boost):
    rankings = []
    relevant_sets = []
    details = []

    for question in dataset:
        chunks = retrieve(
            question["question"],
            index_path=config["index_path"],
            metadata_path=config["metadata_path"],
            candidate_k=20,
            final_k=20,
        )

        if boost:
            chunks = rerank_with_heading_boost(
                question["question"], chunks, boost
            )

        chunks = chunks[:RETRIEVAL_DEPTH]
        ranking = unique_in_order(
            chunk.get("file_name", "Unknown source")
            for chunk in chunks
        )
        relevant = question["relevant_files"]
        rankings.append(ranking)
        relevant_sets.append(relevant)

        if question["id"] in {"Q09", "Q15"}:
            details.append({
                "id": question["id"],
                "boost": boost,
                "ranking": ranking,
                "recall_at_3": recall_at_k(ranking, relevant, K),
                "project_notes": [
                    {
                        "heading": chunk.get("matched_heading", ""),
                        "heading_match": chunk.get("heading_match", False),
                        "score": round(chunk.get("experiment_score", 0), 4),
                    }
                    for chunk in chunks
                    if chunk.get("file_name") == "rag_project_notes.docx"
                ],
            })

    answerable = [
        i for i, question in enumerate(dataset)
        if question["answerable"]
    ]
    recalls = [
        recall_at_k(rankings[i], relevant_sets[i], K)
        for i in answerable
    ]

    summary = {
        "boost": boost,
        "recall_at_3": sum(recalls) / len(recalls) if recalls else 0.0,
        "mrr": mean_reciprocal_rank(
            [rankings[i] for i in answerable],
            [relevant_sets[i] for i in answerable],
        ),
    }
    return summary, details


def main():
    dataset = load_dataset()
    config = STRATEGIES["dynamic"]
    results = []

    for boost in (0.0, 0.05):
        print(f"\nEvaluating heading boost={boost}...")
        summary, details = evaluate(config, dataset, boost)
        results.append({"summary": summary, "details": details})
        print(
            f"Recall@3={summary['recall_at_3']:.3f}, "
            f"MRR={summary['mrr']:.3f}"
        )
        for item in details:
            print(item)

    output = (
        PROJECT_ROOT / "data" / "evaluation" / "results"
        / "heading_boost_experiment.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
