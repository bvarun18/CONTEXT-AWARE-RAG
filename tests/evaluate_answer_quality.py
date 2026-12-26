"""Evaluate the registered project document. Run from the project root.

Use --source-only to test retrieval and excerpt fallback without Ollama.
Keyword checks are smoke tests and require human review for semantic accuracy.
"""
import argparse
import contextlib
import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CASES = [
    ("What is the aim of the project?", [["retrieval"], ["context", "structure"]]),
    ("What does the existing model do?", [["chunk", "retriev"], ["conventional", "existing", "fixed"]]),
    ("What future enhancements are suggested?", [["embedding", "reranker", "llm"], ["adapt", "hierarchical", "domain"]]),
    ("What technologies are used to solve the issue?", [["BM25"], ["embedding", "rerank", "chunk"]]),
    ("Why the tradition model struggles and how to overcome those problems?", [["single", "fixed", "limitation"], ["BM25", "dynamic", "rerank"]]),
    ("What is the role of reranking?", [["rerank"], ["relevant", "evidence", "passage"]]),
    ("How will the proposed system be evaluated?", [["evaluat", "compar"], ["quality", "latency", "cost", "fixed"]]),
    ("What are the project objectives and future enhancements?", [["objective", "design and implement", "develop"], ["future", "adapt", "hierarchical", "domain"]]),
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="firstreview2.docx")
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--debug", action="store_true",
                        help="Include model prompts and responses in the local report.")
    parser.add_argument("--question", help="Run cases containing this text.")
    args = parser.parse_args()
    if args.debug and (not args.report or args.source_only):
        parser.error("--debug requires --report and live evaluation.")
    from src.api import AskRequest, ask, list_documents
    from src.generation import answer_generator as generator
    docs = [d for d in list_documents() if d["file_name"].casefold() == args.file.casefold()]
    if len(docs) != 1:
        parser.error("Register exactly one matching document in the workspace first.")
    results = []
    for question, groups in CASES:
        if args.question and args.question.casefold() not in question.casefold():
            continue
        trace = []
        original_call = generator._call_ollama
        def traced_call(*call_args, **call_kwargs):
            prompt = call_kwargs.get("prompt", call_args[0] if call_args else "")
            entry = {"prompt": prompt}
            trace.append(entry)
            try:
                entry["response"] = original_call(*call_args, **call_kwargs)
                return entry["response"]
            except RuntimeError as exc:
                entry["error"] = str(exc)
                raise
        context = (patch("src.generation.answer_generator._call_ollama", side_effect=RuntimeError("source-only evaluation"))
                   if args.source_only else patch.object(generator, "_call_ollama", side_effect=traced_call)
                   if args.debug else contextlib.nullcontext())
        try:
            with context:
                result = ask(AskRequest(question=question, selected_upload_ids=[docs[0]["upload_id"]], top_k=4))
            answer = result.get("answer", "")
            ids = {s["citation_id"] for s in result.get("sources", [])}
            cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
            checks = {
                "has_citations": bool(cited) and cited <= ids,
                "expected_terms": all(any(term.casefold() in answer.casefold() for term in group) for group in groups),
                "no_unanswered_parts": not result.get("unanswered_parts"),
                "source_scope": all(s.get("upload_id") == docs[0]["upload_id"] for s in result.get("sources", [])),
            }
            if not args.source_only:
                checks["verified_model_answer"] = (
                    result.get("answer_method") != "source_excerpt"
                    and result.get("answer_verified") is True
                    and not result.get("generation_status")
                )
            results.append({"question": question, "passed": all(checks.values()), "checks": checks,
                            "method": result.get("answer_method", "model"),
                            "generation_status": result.get("generation_status"), "answer": answer})
        except Exception as exc:
            results.append({"question": question, "passed": False, "error": str(exc)})
        if args.debug:
            results[-1]["model_trace"] = trace
        print(("PASS " if results[-1]["passed"] else "FAIL ") + question
              + " [" + results[-1].get("method", "error") + "]", flush=True)
    if not results:
        parser.error("No evaluation questions matched.")
    report = {"mode": "source-only" if args.source_only else "live", "passed": sum(r["passed"] for r in results),
              "total": len(results), "results": results}
    print(f'{report["passed"]}/{report["total"]} smoke checks passed')
    if args.report:
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if report["passed"] == report["total"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
