"""Reusable end-to-end evaluation test for Context-Aware RAG.

Runs a compact, realistic suite of answerable and unanswerable questions
across the currently registered documents via `src.api.ask`, verifying:
  - Hybrid retrieval + cross-encoder reranking trace
  - Exclusion of instruction/demonstration appendix chunks
  - Grounded Ollama synthesis and citation validity
  - Proper abstention on unanswerable/off-topic queries

Usage:
    .venv\\Scripts\\python.exe -m tests.evaluate_project
    .venv\\Scripts\\python.exe -m tests.evaluate_project --top-k 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.api as api  # noqa: E402


def _build_cases(by_name: dict[str, str]) -> list[dict]:
    cases: list[dict] = []

    if "research paper1.pdf" in by_name:
        cases.extend([
            {
                "id": "RAG-1",
                "file": "research paper1.pdf",
                "type": "answerable",
                "question": "What are the two RAG formulations compared in this paper?",
                "expected_terms": ["rag-sequence", "rag-token"],
                "min_terms": 2,
            },
            {
                "id": "RAG-2",
                "file": "research paper1.pdf",
                "type": "unanswerable",
                "question": "What is the exact GPU hourly billing rate paid by the authors?",
            },
        ])

    if "research paper2.pdf" in by_name:
        cases.extend([
            {
                "id": "DPR-1",
                "file": "research paper2.pdf",
                "type": "answerable",
                "question": "What encoder architecture and similarity function does DPR use?",
                "expected_terms": ["bert", "dot product", "dual-encoder", "bi-encoder"],
                "min_terms": 2,
            },
            {
                "id": "DPR-2",
                "file": "research paper2.pdf",
                "type": "unanswerable",
                "question": "What is the carbon footprint in kilograms of CO2 for training DPR?",
            },
        ])

    if "research paper3.pdf" in by_name:
        cases.extend([
            {
                "id": "SUR-1",
                "file": "research paper3.pdf",
                "type": "answerable",
                "question": "What are the three RAG paradigms discussed in the paper?",
                "expected_terms": ["naive rag", "advanced rag", "modular rag"],
                "min_terms": 3,
            },
            {
                "id": "SUR-2",
                "file": "research paper3.pdf",
                "type": "answerable",
                "question": "What are the techniques used in this project to solve the problem?",
                "expected_terms": ["rerank", "query", "granularity", "retriev"],
                "min_terms": 2,
            },
        ])

    if "research paper4.pdf" in by_name:
        cases.extend([
            {
                "id": "LITM-1",
                "file": "research paper4.pdf",
                "type": "answerable",
                "question": "How does the position of relevant information affect language model performance?",
                "expected_terms": ["beginning", "end", "middle", "u-shaped"],
                "min_terms": 3,
            },
            {
                "id": "LITM-2",
                "file": "research paper4.pdf",
                "type": "unanswerable",
                "question": "What is the OpenAI API latency in milliseconds for GPT-4?",
            },
        ])

    if "research paper6.pdf" in by_name:
        cases.extend([
            {
                "id": "SR-1",
                "file": "research paper6.pdf",
                "type": "answerable",
                "question": "What technologies and methods are used in the proposed system?",
                "expected_terms": ["self-rag", "reflection", "retriev", "critique", "llama", "contriever"],
                "min_terms": 2,
                "forbid_terms": ["bm25"],
            },
            {
                "id": "SR-2",
                "file": "research paper6.pdf",
                "type": "answerable",
                "question": "What datasets are used to evaluate SELF-RAG?",
                "expected_terms": ["popqa", "triviaqa", "pubhealth", "arc"],
                "min_terms": 2,
            },
            {
                "id": "SR-3",
                "file": "research paper6.pdf",
                "type": "unanswerable",
                "question": "What is the Bitcoin price in December 2026?",
            },
        ])

    if "research paper5.pdf" in by_name:
        cases.extend([
            {
                "id": "RG-1",
                "file": "research paper5.pdf",
                "type": "answerable",
                "question": "What are the three quality aspects measured by Ragas?",
                "expected_terms": ["faithfulness", "answer relevance", "context relevance"],
                "min_terms": 3,
            },
            {
                "id": "RG-2",
                "file": "research paper5.pdf",
                "type": "answerable",
                "question": "What dataset is used to validate Ragas against human judgments?",
                "expected_terms": ["wikieval"],
                "min_terms": 1,
            },
            {
                "id": "RG-3",
                "file": "research paper5.pdf",
                "type": "unanswerable",
                "question": "How many GPU hours were used to train Ragas?",
            },
        ])

    if "firstreview2.docx" in by_name:
        cases.extend([
            {
                "id": "FR-1",
                "file": "firstreview2.docx",
                "type": "answerable",
                "question": "What is the aim of this project and its key objectives?",
                "expected_terms": ["dynamic", "chunking", "hybrid"],
                "min_terms": 2,
            },
            {
                "id": "FR-2",
                "file": "firstreview2.docx",
                "type": "answerable",
                "question": "What are the five system modules?",
                "expected_terms": ["module 1", "module 2", "module 3", "module 4", "module 5"],
                "min_terms": 5,
            },
            {
                "id": "FR-3",
                "file": "firstreview2.docx",
                "type": "unanswerable",
                "question": "What is the final measured F1 score of the implemented system?",
            },
            {
                "id": "FR-4",
                "file": "firstreview2.docx",
                "type": "answerable",
                "question": "what issue is solved by this model and what are future enhancements",
                "expected_terms": ["chunking", "future", "reranker", "hierarchical"],
                "min_terms": 2,
            },
        ])

    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end ContextRAG evaluation.")
    parser.add_argument("--top-k", type=int, default=4, help="Passages to retrieve per question.")
    parser.add_argument("--output", type=str, default="data/evaluation/results/project_smoke_eval.json")
    args = parser.parse_args()

    docs = api.list_documents()
    if not docs:
        print("No documents registered in data/uploads/registry.json.")
        return 1

    by_name = {doc["file_name"]: doc["upload_id"] for doc in docs}
    cases = _build_cases(by_name)
    if not cases:
        print(f"Registered documents do not match built-in suite: {list(by_name)}")
        return 1

    print(f"Evaluating {len(cases)} questions across {len(by_name)} document(s) (top_k={args.top_k})...\n")
    results: list[dict] = []

    for case in cases:
        uid = by_name[case["file"]]
        t0 = time.perf_counter()
        try:
            response = api.ask(
                api.AskRequest(
                    question=case["question"],
                    top_k=args.top_k,
                    selected_upload_ids=[uid],
                )
            )
        except Exception as exc:
            print(f"[{case['id']}] ERROR | {case['file']} | {exc}")
            results.append({**case, "passed": False, "error": str(exc)})
            continue

        elapsed = round(time.perf_counter() - t0, 2)
        trace = response.get("retrieval_trace") or {}
        sections = [p.get("section_heading") for p in trace.get("passages", [])]
        status = response.get("verification_status")
        grounded = response.get("grounded")
        answer = response.get("answer") or ""
        answer_low = answer.lower()
        cited = [s.get("citation_id") for s in (response.get("sources") or [])]

        issues: list[str] = []
        bad_sections = [
            s for s in sections
            if s and "FULL LIST OF INSTRUCTIONS" in s.upper()
        ]
        if bad_sections:
            issues.append(f"appendix_leak={bad_sections}")

        if case["type"] == "answerable":
            if status != "verified":
                issues.append(f"status={status}")
            if not cited:
                issues.append("no_citations")
            hits = [t for t in case["expected_terms"] if t in answer_low]
            if len(hits) < case["min_terms"]:
                issues.append(f"terms={hits}/{case['expected_terms']}")
            for forbidden in case.get("forbid_terms", []):
                if forbidden in answer_low:
                    issues.append(f"forbidden_term={forbidden}")
            passed = not issues
        else:
            if not (grounded is False and status == "abstained"):
                issues.append(f"expected_abstain_got_status={status}_grounded={grounded}")
            passed = not issues

        label = "PASS" if passed else "FAIL"
        print(f"[{case['id']}] {label} ({elapsed:.1f}s) | {case['file']} | status={status} | cited={cited} | issues={issues}")
        print(f"  Q: {case['question']}")
        print(f"  SECTIONS: {sections}")
        print(f"  A: {answer[:280].replace(chr(10), ' ')}")

        results.append({
            "id": case["id"],
            "file": case["file"],
            "type": case["type"],
            "question": case["question"],
            "passed": passed,
            "status": status,
            "grounded": grounded,
            "time_s": elapsed,
            "sections": sections,
            "cited": cited,
            "issues": issues,
            "answer": answer,
        })

    passed_total = sum(1 for r in results if r.get("passed"))
    ans_cases = [r for r in results if r.get("type") == "answerable"]
    un_cases = [r for r in results if r.get("type") == "unanswerable"]
    avg_time = sum(r.get("time_s", 0.0) for r in results) / max(1, len(results))

    summary = {
        "total": len(results),
        "passed": passed_total,
        "answerable_passed": sum(1 for r in ans_cases if r.get("passed")),
        "answerable_total": len(ans_cases),
        "unanswerable_passed": sum(1 for r in un_cases if r.get("passed")),
        "unanswerable_total": len(un_cases),
        "avg_latency_s": round(avg_time, 2),
        "results": results,
    }

    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 75)
    print(
        f"SUMMARY: {passed_total}/{len(results)} PASSED | "
        f"Answerable: {summary['answerable_passed']}/{summary['answerable_total']} | "
        f"Unanswerable: {summary['unanswerable_passed']}/{summary['unanswerable_total']} | "
        f"Avg: {avg_time:.1f}s"
    )
    print(f"Report saved to: {out_path}")
    return 0 if passed_total == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
