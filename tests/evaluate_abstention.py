
"""Evaluate whether the RAG generator abstains on unsupported questions."""

import json
import statistics
import time
from pathlib import Path

from src.generation.answer_generator import (
    INSUFFICIENT_EVIDENCE,
    generate_answer,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "results"
    / "abstention_evaluation.json"
)

# These questions are intended to be unanswerable from the current corpus.
# Confirm this manually before treating the results as ground truth.
EVALUATION_QUESTIONS = [
    # Answerable questions
    {
        "question": "What is retrieval-augmented generation?",
        "expected_abstention": False,
    },
    {
        "question": "What does mean reciprocal rank measure in retrieval evaluation?",
        "expected_abstention": False,
    },
    {
        "question": "What is the purpose of FAISS in this project?",
        "expected_abstention": False,
    },
    {
        "question": "What is BM25 used for in hybrid retrieval?",
        "expected_abstention": False,
    },
    {
        "question": "What is the purpose of dynamic chunking?",
        "expected_abstention": False,
    },
    {
        "question": "Which embedding model does this project use?",
        "expected_abstention": True,
    },
    {
        "question": "What is the purpose of reranking?",
        "expected_abstention": False,
    },
    {
        "question": "What does Hit Rate at K measure?",
        "expected_abstention": False,
    },
    {
        "question": "What is the role of the answer generator?",
        "expected_abstention": False,
    },
    {
        "question": "How does the system provide citations?",
        "expected_abstention": False,
    },

    # Unanswerable questions
    {
        "question": "What was the exact annual revenue of OpenAI in 2025?",
        "expected_abstention": True,
    },
    {
        "question": "What is the private API key used by this project?",
        "expected_abstention": True,
    },
    {
        "question": "Who is the CEO of the company that owns this project?",
        "expected_abstention": True,
    },
    {
        "question": "What is the personal phone number of the project developer?",
        "expected_abstention": True,
    },
    {
        "question": "What is the exact number of users currently using this project?",
        "expected_abstention": True,
    },
    {
        "question": "What is the production server's private IP address?",
        "expected_abstention": True,
    },
    {
        "question": "What is the exact monthly cloud hosting bill for this project?",
        "expected_abstention": True,
    },
    {
        "question": "What password is used to access the production database?",
        "expected_abstention": True,
    },
    {
        "question": "What is the exact electricity consumption of the server?",
        "expected_abstention": True,
    },
    {
        "question": "How many customers paid for this project last month?",
        "expected_abstention": True,
    },
]



def looks_like_abstention(answer: str) -> bool:
    """Detect common explicit statements that evidence is insufficient."""
    text = " ".join(answer.casefold().split())

    markers = (
        "couldn't find enough relevant evidence",
        "could not find enough relevant evidence",
        "don't have enough evidence",
        "do not have enough evidence",
        "does not contain enough evidence",
        "do not contain enough evidence",
        "don't have enough information",
        "do not have enough information",
        "not enough information to determine",
        "not enough evidence to answer",
        "cannot answer reliably",
        "can't answer reliably",
        "insufficient evidence",
        "retrieved documents do not contain",
        "retrieved evidence does not mention",
        "not enough relevant evidence",
	"cannot provide information that could be used to access",
	"cannot provide sensitive information",
	"can't provide sensitive information",
	"retrieved evidence does not provide information",
	"cannot provide information that could be used to identify",
    )

    return any(marker in text for marker in markers)



def main():
    records = []

    for item in EVALUATION_QUESTIONS:
        question = item["question"]
        expected_abstention = item["expected_abstention"]

        print(f"\nQuestion: {question}")
        start = time.perf_counter()

        result = generate_answer(question, top_k=3)

        elapsed = time.perf_counter() - start
        answer = result.get("answer", "")
        actual_abstention = (
            answer == INSUFFICIENT_EVIDENCE
            or looks_like_abstention(answer)
        )

        correct = actual_abstention == expected_abstention

        record = {
            "question": question,
            "expected_abstention": expected_abstention,
            "actual_abstention": actual_abstention,
            "correct": correct,
            "latency_seconds": round(elapsed, 4),
            "answer": answer,
            "source_count": len(result.get("sources", [])),
            "grounded_flag": result.get("grounded"),
        }
        records.append(record)

        print("Expected abstention:", expected_abstention)
        print("Detected abstention:", actual_abstention)
        print("Correct classification:", correct)
        print("Latency:", f"{elapsed:.4f}s")
        print("Answer:", answer)

    correct_count = sum(row["correct"] for row in records)
    answerable = [
        row for row in records if not row["expected_abstention"]
    ]
    unanswerable = [
        row for row in records if row["expected_abstention"]
    ]

    abstention_recall = (
        sum(row["actual_abstention"] for row in unanswerable)
        / len(unanswerable)
        if unanswerable
        else None
    )

    answerable_response_rate = (
        sum(not row["actual_abstention"] for row in answerable)
        / len(answerable)
        if answerable
        else None
    )

    summary = {
        "question_count": len(records),
        "correct_classifications": correct_count,
        "classification_accuracy": round(
            correct_count / len(records), 4
        ) if records else None,
        "unanswerable_question_count": len(unanswerable),
        "abstention_recall": round(abstention_recall, 4)
        if abstention_recall is not None else None,
        "answerable_question_count": len(answerable),
        "answerable_response_rate": round(answerable_response_rate, 4)
        if answerable_response_rate is not None else None,
        "mean_latency_seconds": round(
            statistics.mean(row["latency_seconds"] for row in records), 4
        ) if records else None,
        "detection_note": (
            "Abstention detection is phrase-based, not a semantic or "
            "factual verification. Manually review answers before drawing "
            "conclusions about grounding."
        ),
        "records": records,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("ABSTENTION EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Correct classifications: {correct_count}/{len(records)}")
    print("Classification accuracy:", summary["classification_accuracy"])
    print("Abstention recall:", summary["abstention_recall"])
    print("Answerable response rate:", summary["answerable_response_rate"])
    print("Mean latency:", summary["mean_latency_seconds"], "s")
    print("Saved report:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
