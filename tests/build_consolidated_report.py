
import json
from pathlib import Path


RESULTS_DIR = Path("data/evaluation/results")


def load_json(filename):
    path = RESULTS_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Required evaluation file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_report():
    # Load all existing evaluation results.
    retrieval = load_json("retrieval_strategy_comparison.json")

    grounding_files = {
        "Baseline": "claim_grounding_baseline_metrics.json",
        "Experiment 1": "claim_grounding_improved_metrics.json",
        "Experiment 2": "claim_grounding_exp2_metrics.json",
    }

    citation_analysis = load_json("saved_citation_analysis.json")
    sentence_analysis = load_json("sentence_citation_coverage.json")
    abstention = load_json("abstention_evaluation.json")

    end_to_end_files = {
        "Baseline": "end_to_end_baseline.json",
        "Experiment 1": "end_to_end_improved.json",
        "Experiment 2": "end_to_end_exp2.json",
    }

    grounding = {
        name: load_json(filename)
        for name, filename in grounding_files.items()
    }

    end_to_end = {
        name: load_json(filename)
        for name, filename in end_to_end_files.items()
    }

    citation_by_name = {
        item["experiment"]: item
        for item in citation_analysis
    }

    sentence_by_name = {
        item["experiment"]: item
        for item in sentence_analysis
    }

    # Build a structured consolidated result.
    consolidated = {
        "project": "Context-Aware RAG System",
        "retrieval_evaluation": retrieval,
        "prompt_experiments": {},
        "abstention_evaluation": abstention,
        "methodological_notes": [
            "Retrieval evaluation uses 30 questions, including 28 answerable and 2 unanswerable questions.",
            "Prompt experiments use 5 questions each, including 4 answerable and 1 unanswerable question.",
            "Claim grounding labels were manually assigned and should be treated as provisional.",
            "Sentence citation coverage measures citation presence, not factual correctness.",
            "Citation ID validation checks identifier consistency, not evidence support.",
            "Abstention classification uses a phrase-based detector, not semantic verification.",
            "Retrieval latency excludes answer generation latency.",
            "The prompt experiment sample is small and does not establish statistical significance.",
        ],
    }

    for name in ["Baseline", "Experiment 1", "Experiment 2"]:
        claim = grounding[name]["claim_metrics"]
        citation = grounding[name]["citation_metrics"]
        sentence = sentence_by_name[name]
        format_check = citation_by_name[name]
        answer = end_to_end[name]

        consolidated["prompt_experiments"][name] = {
            "model": answer["model"],
            "question_count": answer["question_count"],
            "successful_count": answer["successful_count"],
            "failed_count": answer["failed_count"],
            "mean_latency_seconds": answer["mean_latency_seconds"],
            "median_latency_seconds": answer["median_latency_seconds"],
            "claim_grounding": claim,
            "claim_citation_metrics": citation,
            "sentence_citation_analysis": sentence,
            "citation_format_analysis": format_check,
            "end_to_end_citation_coverage": answer["citation_coverage"],
            "valid_citation_id_answers": answer["results_with_valid_citation_ids"],
            "correct_abstentions_detected": answer["correct_abstentions_detected"],
            "unanswerable_question_count": answer["unanswerable_question_count"],
        }

    # Generate Markdown report.
    lines = []

    lines.append("# Consolidated Evaluation Report")
    lines.append("")
    lines.append("## Context-Aware RAG System")
    lines.append("")
    lines.append("### 1. Evaluation Overview")
    lines.append("")
    lines.append(
        "This report consolidates retrieval evaluation, manual claim-level "
        "grounding review, citation analysis, sentence-level citation presence, "
        "abstention evaluation, and end-to-end answer-generation performance."
    )
    lines.append("")

    # Retrieval results.
    lines.append("### 2. Retrieval Evaluation")
    lines.append("")
    lines.append("The retrieval benchmark contains 30 questions: 28 answerable and 2 unanswerable.")
    lines.append("")
    lines.append("| Metric | FAISS-only | Hybrid |")
    lines.append("|---|---:|---:|")

    faiss = retrieval["strategies"]["faiss_only"]
    hybrid = retrieval["strategies"]["hybrid"]

    for group, label in [
        ("all_questions", "All questions"),
        ("answerable_questions", "Answerable questions"),
    ]:
        f = faiss[group]
        h = hybrid[group]

        lines.append(
            f"| {label} Hit Rate@3 | {f['hit_rate_at_3']:.2%} | {h['hit_rate_at_3']:.2%} |"
        )
        lines.append(
            f"| {label} MRR@3 | {f['mrr_at_3']:.4f} | {h['mrr_at_3']:.4f} |"
        )
        lines.append(
            f"| {label} Precision@3 | {f['mean_precision_at_3']:.4f} | {h['mean_precision_at_3']:.4f} |"
        )
        lines.append(
            f"| {label} Mean retrieval latency | {f['mean_latency_seconds']:.4f}s | {h['mean_latency_seconds']:.4f}s |"
        )

    lines.append("")
    lines.append(
        "Hybrid retrieval achieved higher Hit Rate@3 and MRR@3 than FAISS-only "
        "retrieval in this benchmark. Its mean retrieval latency was also higher."
    )
    lines.append("")

    # Prompt experiment comparison.
    lines.append("### 3. Prompt Experiment Comparison")
    lines.append("")
    lines.append("| Metric | Baseline | Experiment 1 | Experiment 2 |")
    lines.append("|---|---:|---:|---:|")

    metric_rows = [
        (
            "Applicable claims",
            lambda x: str(x["claim_grounding"]["total_applicable_claims"]),
        ),
        (
            "Fully supported claims",
            lambda x: f"{x['claim_grounding']['fully_supported_rate_percent']:.2f}%",
        ),
        (
            "Partially supported claims",
            lambda x: f"{x['claim_grounding']['partially_supported_rate_percent']:.2f}%",
        ),
        (
            "Unsupported claims",
            lambda x: f"{x['claim_grounding']['unsupported_claim_rate_percent']:.2f}%",
        ),
        (
            "Claim-level citation coverage",
            lambda x: f"{x['claim_citation_metrics']['citation_coverage_percent']:.2f}%",
        ),
        (
            "Fully supported citations",
            lambda x: f"{x['claim_citation_metrics']['fully_supported_citation_rate_percent']:.2f}%",
        ),
        (
            "Sentence citation presence",
            lambda x: f"{x['sentence_citation_analysis']['sentence_citation_coverage_percent']:.2f}%",
        ),
        (
            "Malformed citation count",
            lambda x: str(x['citation_format_analysis']['total_malformed_citations']),
        ),
        (
            "Invalid source ID count",
            lambda x: str(x['citation_format_analysis']['total_invalid_source_ids']),
        ),
        (
            "Mean answer latency",
            lambda x: f"{x['mean_latency_seconds']:.3f}s",
        ),
        (
            "Median answer latency",
            lambda x: f"{x['median_latency_seconds']:.3f}s",
        ),
    ]

    for label, getter in metric_rows:
        values = [
            getter(consolidated["prompt_experiments"][name])
            for name in ["Baseline", "Experiment 1", "Experiment 2"]
        ]
        lines.append(f"| {label} | {values[0]} | {values[1]} | {values[2]} |")

    lines.append("")
    lines.append(
        "Each prompt experiment contains five questions: four answerable and "
        "one unanswerable. Claim counts differ between experiments, so "
        "percentages should be interpreted with their denominators."
    )
    lines.append("")

    # Claim grounding.
    lines.append("### 4. Claim-Level Grounding")
    lines.append("")
    lines.append(
        "Claim-level grounding was manually reviewed. The labels are provisional "
        "and are not independent multi-annotator ground truth."
    )
    lines.append("")
    lines.append(
        "The baseline has the highest fully supported claim rate (83.33%). "
        "Experiment 2 records 80%, while Experiment 1 records 50%. "
        "Experiment 2 also contains one unsupported claim."
    )
    lines.append("")

    # Citation quality.
    lines.append("### 5. Citation Quality")
    lines.append("")
    lines.append(
        "Experiment 1 has the highest claim-level citation coverage (87.50%) "
        "and sentence-level citation presence (87.50%). However, only 14.29% "
        "of its assessed citations were fully supported in the manual review."
    )
    lines.append("")
    lines.append(
        "Experiment 2 has three malformed citation references in one answer. "
        "No invalid source IDs were detected in any of the three saved reports."
    )
    lines.append("")
    lines.append(
        "Citation presence and citation ID consistency do not establish that "
        "a cited source supports the associated factual claim."
    )
    lines.append("")

    # Abstention.
    lines.append("### 6. Abstention Evaluation")
    lines.append("")
    lines.append(f"- Questions evaluated: {abstention['question_count']}")
    lines.append(f"- Correct classifications: {abstention['correct_classifications']}")
    lines.append(f"- Classification accuracy: {abstention['classification_accuracy']:.2%}")
    lines.append(f"- Unanswerable questions: {abstention['unanswerable_question_count']}")
    lines.append(f"- Abstention recall: {abstention['abstention_recall']:.2%}")
    lines.append(f"- Answerable response rate: {abstention['answerable_response_rate']:.2%}")
    lines.append(f"- Mean latency: {abstention['mean_latency_seconds']:.4f}s")
    lines.append("")
    lines.append(
        "The abstention detector is phrase-based. Its reported accuracy does "
        "not independently verify whether answers are factually grounded or "
        "whether an abstention was semantically appropriate."
    )
    lines.append("")

    # End-to-end results.
    lines.append("### 7. End-to-End Answer Generation")
    lines.append("")
    lines.append(
        "All three prompt experiments used the llama3.2:3b model and completed "
        "all five questions without recorded execution failures."
    )
    lines.append("")
    lines.append("| Experiment | Successful | Failed | Mean latency | Median latency |")
    lines.append("|---|---:|---:|---:|---:|")

    for name, data in consolidated["prompt_experiments"].items():
        lines.append(
            f"| {name} | {data['successful_count']} | {data['failed_count']} "
            f"| {data['mean_latency_seconds']:.3f}s "
            f"| {data['median_latency_seconds']:.3f}s |"
        )

    lines.append("")

    # Overall findings.
    lines.append("### 8. Overall Findings")
    lines.append("")
    lines.append("1. Hybrid retrieval outperformed FAISS-only retrieval on Hit Rate@3 and MRR@3 in the 30-question retrieval benchmark.")
    lines.append("2. The baseline prompt achieved the highest fully supported claim rate in the manual review.")
    lines.append("3. Experiment 1 achieved the highest citation presence and coverage measurements, but had weaker fully supported citation results.")
    lines.append("4. Experiment 2 had the longest mean answer latency, the lowest sentence citation presence, and three malformed citation references.")
    lines.append("5. Abstention classification achieved 100% in the 20-question phrase-based evaluation, but requires semantic manual review.")
    lines.append("")
    lines.append("### 9. Limitations")
    lines.append("")
    lines.append("- The retrieval benchmark contains only 30 questions.")
    lines.append("- Each retrieval query has one manually assigned target section; Precision@3 may undercount other relevant sections.")
    lines.append("- The prompt comparison contains only five questions per experiment.")
    lines.append("- Manually assigned claim labels are provisional.")
    lines.append("- Sentence-level citation presence is a heuristic, not claim verification.")
    lines.append("- Citation ID validity checks identifier consistency, not evidence entailment.")
    lines.append("- Phrase-based abstention detection does not establish semantic correctness.")
    lines.append("- Retrieval latency and answer-generation latency measure different stages.")
    lines.append("- No statistical significance testing was performed.")
    lines.append("")
    lines.append("### 10. Conclusion")
    lines.append("")
    lines.append(
        "The evaluation indicates that hybrid retrieval improves retrieval "
        "ranking performance over FAISS-only retrieval in the tested dataset. "
        "The prompt experiments show trade-offs between claim grounding, "
        "citation coverage, citation formatting, and response latency. "
        "The current evidence does not establish a single best prompt across "
        "all evaluation dimensions. Larger question sets, independently "
        "reviewed claim labels, and claim-to-source verification are needed "
        "for stronger conclusions."
    )
    lines.append("")

    markdown_path = RESULTS_DIR / "consolidated_evaluation_report.md"
    json_path = RESULTS_DIR / "consolidated_evaluation_metrics.json"

    markdown_path.write_text("\n".join(lines), encoding="utf-8")

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(consolidated, file, indent=4)

    print("\nCONSOLIDATED EVALUATION REPORT CREATED")
    print(f"\nMarkdown report: {markdown_path}")
    print(f"JSON metrics:    {json_path}")
    print("\nOriginal evaluation files were not modified.")


if __name__ == "__main__":
    build_report()
