"""Paper Eval v2: Live Ollama validation on unseen_v2 + 7 historical False Verified cases.

Two-phase hot-model execution:
  Phase 1: llama3.2:3b generation + verification (+ detect_ambiguity router)
  Phase 2: llama3.1:8b independent judge (same strict rubric as paper_eval_v1)

Saves strictly under data/evaluation/paper_eval_v2/ without touching v1!
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluation.run_paper_answer_eval import (
    GEN_MODEL,
    JUDGE_MODEL,
    JUDGE_PROMPT_TEMPLATE,
    build_evidence_block,
    call_judge,
    check_ollama,
    deterministic_citation_scores,
    extract_citations,
    is_abstention,
    is_clarification,
    is_partial,
)
from src.generation.answer_generator import generate_answer
from src.retrieval.query_analyzer import detect_ambiguity, normalize_query_text

V1_DIR = ROOT / "data" / "evaluation" / "paper_eval_v1"
OUT = ROOT / "data" / "evaluation" / "paper_eval_v2"
REGRESSION_QIDS = ["Q008", "Q024", "Q052", "Q056", "Q068", "Q072", "Q128"]


def summarize(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    ans_rows = [r for r in rows if r["answerability_label"] == "answerable"]
    unans_rows = [r for r in rows if r["answerability_label"] == "unanswerable"]
    part_rows = [r for r in rows if r["answerability_label"] == "partially_answerable"]
    amb_rows = [r for r in rows if r["answerability_label"] == "ambiguous"]
    ok_j = [r for r in rows if r.get("judge") is not None]

    def mean_j(k: str, sub: list[dict[str, Any]] | None = None) -> float | None:
        src = sub if sub is not None else ok_j
        vals = [float(r["judge"][k]) for r in src if r.get("judge") and r["judge"].get(k) is not None]
        return round(statistics.mean(vals), 4) if vals else None

    ver_rows = [r for r in rows if str(r.get("verification_status") or "").lower() == "verified"]
    fv = 0
    for r in ver_rows:
        j = r.get("judge") or {}
        if (
            r["answerability_label"] in ("unanswerable", "ambiguous")
            or (j.get("faithfulness") is not None and float(j["faithfulness"]) < 0.7)
            or (j.get("answer_relevance") is not None and float(j["answer_relevance"]) < 0.6)
        ):
            fv += 1

    unsup = [int(r["judge"]["unsupported_claims_count"]) for r in ok_j if r["judge"].get("unsupported_claims_count") is not None]
    beh = [1.0 if r["judge"].get("behavior_ok") else 0.0 for r in ok_j if "behavior_ok" in r["judge"]]
    cit_prec = [float(r["citation_doc_precision"]) for r in ans_rows + part_rows if r.get("citation_doc_precision") is not None]
    cit_cov = [float(r["citation_coverage"]) for r in ans_rows if r.get("citation_coverage") is not None]

    return {
        "subset": label,
        "n_questions": len(rows),
        "judge_correctness_all": mean_j("answer_correctness"),
        "judge_relevance_all": mean_j("answer_relevance"),
        "judge_faithfulness_all": mean_j("faithfulness"),
        "judge_comparison_completeness": mean_j("comparison_completeness"),
        "judge_behavior_ok_rate": round(statistics.mean(beh), 4) if beh else None,
        "unsupported_claim_rate": round(sum(1 for c in unsup if c > 0) / len(unsup), 4) if unsup else None,
        "citation_doc_precision": round(statistics.mean(cit_prec), 4) if cit_prec else None,
        "citation_coverage_answerable": round(statistics.mean(cit_cov), 4) if cit_cov else None,
        "correct_abstention_rate": round(sum(1 for r in unans_rows if r["is_abstention"]) / len(unans_rows), 4) if unans_rows else None,
        "over_abstention_rate": round(sum(1 for r in ans_rows if r["is_abstention"]) / len(ans_rows), 4) if ans_rows else None,
        "partial_evidence_accuracy": round(sum(1 for r in part_rows if r["is_partial"] and r["citation_present"]) / len(part_rows), 4) if part_rows else None,
        "ambiguity_clarify_rate": round(sum(1 for r in amb_rows if r["is_clarification"]) / len(amb_rows), 4) if amb_rows else None,
        "n_verified_badge": len(ver_rows),
        "false_verified_count": fv,
        "false_verified_rate": round(fv / len(ver_rows), 4) if ver_rows else 0.0,
        "median_gen_ms": round(statistics.median(r["gen_total_ms"] for r in rows), 1) if rows else 0.0,
        "mean_input_tokens_est": round(statistics.mean(r["input_tokens_est"] for r in rows), 1) if rows else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Resume from phase checkpoint files")
    args = parser.parse_args()

    models = check_ollama()
    print("Ollama models:", models, flush=True)
    if not any(GEN_MODEL in m for m in models):
        print(f"Missing {GEN_MODEL}")
        return 1
    use_judge = any(JUDGE_MODEL in m for m in models)

    unseen_qs = json.loads((OUT / "unseen_v2_dataset.json").read_text(encoding="utf-8"))
    v1_qs = {q["question_id"]: q for q in json.loads((V1_DIR / "dataset.json").read_text(encoding="utf-8"))}
    reg_qs = [dict(v1_qs[qid], _subset="fv_regression_7") for qid in REGRESSION_QIDS if qid in v1_qs]
    for q in unseen_qs:
        q["_subset"] = "unseen_v2"
    all_targets = unseen_qs + reg_qs

    # Load G_v2_attach top-5 passages produced by run_paper_eval_v2.py
    ret_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for line in (OUT / "retrieval_v2_per_question.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["experiment"] == "G_v2_attach":
            ret_map[(r["dataset"], r["question_id"])] = r["top5_passages"]

    p1_ckpt = OUT / "phase1_gen_v2_checkpoint.jsonl"
    p2_ckpt = OUT / "phase2_judge_v2_checkpoint.jsonl"

    # Phase 1: Generate ALL answers with hot llama3.2:3b (checkpointed per row)
    p1_done: dict[tuple[str, str], dict[str, Any]] = {}
    if args.resume and p1_ckpt.exists():
        for line in p1_ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                p1_done[(r["subset"], r["question_id"])] = r
        print(f"Phase 1 resume: {len(p1_done)}/{len(all_targets)} cached.", flush=True)

    gen_rows: list[dict[str, Any]] = []
    t_p1 = time.perf_counter()
    print(f"\n=== PHASE 1: Generation ({GEN_MODEL}) on {len(all_targets)} items ===", flush=True)
    with p1_ckpt.open("a" if (args.resume and p1_done) else "w", encoding="utf-8") as cf1:
        for i, item in enumerate(all_targets, start=1):
            qid = item["question_id"]
            subset = item["_subset"]
            ds_key = "unseen_v2" if subset == "unseen_v2" else "v1_test_regression"
            passages = ret_map.get((ds_key, qid), [])
            if (subset, qid) in p1_done:
                cached = dict(p1_done[(subset, qid)])
                cached["_ev_block"] = build_evidence_block(passages)
                gen_rows.append(cached)
                continue
            t0 = time.perf_counter()
            used_router = False
            failure_reason = None
            try:
                clar = detect_ambiguity(normalize_query_text(item["question_text"]))
                if clar:
                    used_router = True
                    answer, v_status, cited = clar, "clarification_needed", []
                else:
                    res = generate_answer(
                        question=item["question_text"],
                        top_k=5,
                        candidate_k=30,
                        model=GEN_MODEL,
                        verifier_model=GEN_MODEL,
                        retrieved_chunks=passages,
                        expand_context=False,  # Expansion already attached inside G_v2_attach!
                    )
                    answer = str(res.get("answer") or "")
                    v_status = str(res.get("verification_status") or ("verified" if res.get("answer_verified") else "unverified"))
                    cited = extract_citations(res)
            except Exception as exc:
                answer, v_status, cited, failure_reason = "", "Error", [], str(exc)
            gen_ms = (time.perf_counter() - t0) * 1000.0
            abstained = is_abstention(answer, v_status)
            partial = is_partial(answer, v_status)
            clarify = is_clarification(answer, v_status)
            cit = deterministic_citation_scores(item, cited, abstained)
            ev_block = build_evidence_block(passages)
            row = {
                "subset": subset,
                "question_id": qid,
                "question_category": item["question_category"],
                "answerability_label": item["answerability_label"],
                "expected_behavior": item["expected_behavior"],
                "question_text": item["question_text"],
                "reference_answer": item["reference_answer"],
                "relevant_document_ids": item["relevant_document_ids"],
                "answer": answer,
                "verification_status": v_status,
                "used_ambiguity_router": used_router,
                "cited_files": cited,
                "is_abstention": abstained,
                "is_partial": partial,
                "is_clarification": clarify,
                **cit,
                "input_tokens_est": round((len(item["question_text"].split()) + len(ev_block.split())) * 1.33, 1),
                "output_tokens_est": round(len(answer.split()) * 1.33, 1),
                "gen_total_ms": round(gen_ms, 1),
                "failure_reason": failure_reason,
            }
            cf1.write(json.dumps(row, ensure_ascii=False) + "\n")
            cf1.flush()
            row_with_ev = dict(row)
            row_with_ev["_ev_block"] = ev_block
            gen_rows.append(row_with_ev)
            print(f"[P1 {i}/{len(all_targets)}] {subset} | {qid} ({item['question_category']}) -> {v_status} ({gen_ms/1000:.1f}s)", flush=True)
    print(f"Phase 1 done in {(time.perf_counter()-t_p1)/60:.1f} min.", flush=True)

    # Phase 2: Judge ALL answers with hot llama3.1:8b (checkpointed per row)
    p2_done: dict[tuple[str, str], dict[str, Any]] = {}
    if args.resume and p2_ckpt.exists():
        for line in p2_ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                p2_done[(r["subset"], r["question_id"])] = r
        print(f"Phase 2 resume: {len(p2_done)}/{len(gen_rows)} cached.", flush=True)

    t_p2 = time.perf_counter()
    print(f"\n=== PHASE 2: Independent Judge ({JUDGE_MODEL}) ===", flush=True)
    with p2_ckpt.open("a" if (args.resume and p2_done) else "w", encoding="utf-8") as cf2:
        for i, row in enumerate(gen_rows, start=1):
            ev_block = row.pop("_ev_block")
            key = (row["subset"], row["question_id"])
            if key in p2_done:
                row.update({
                    "judge": p2_done[key].get("judge"),
                    "judge_raw": p2_done[key].get("judge_raw", ""),
                    "judge_ms": p2_done[key].get("judge_ms", 0.0),
                    "judge_model": p2_done[key].get("judge_model"),
                })
                continue
            jp = None
            jraw = ""
            jms = 0.0
            if use_judge and not row.get("failure_reason"):
                prompt = JUDGE_PROMPT_TEMPLATE.format(
                    category=row["question_category"],
                    answerability=row["answerability_label"],
                    expected_behavior=row["expected_behavior"],
                    relevant_docs=", ".join(row["relevant_document_ids"]) or "(none)",
                    question=row["question_text"],
                    reference_answer=row["reference_answer"],
                    evidence_block=ev_block,
                    answer=row["answer"] or "(empty)",
                    cited_files=", ".join(row["cited_files"]) or "(none)",
                )
                try:
                    jp, jraw, jms = call_judge(prompt, model=JUDGE_MODEL)
                except Exception as exc:
                    jraw = f"judge_error: {exc}"
            row.update({"judge": jp, "judge_raw": jraw, "judge_ms": round(jms, 1), "judge_model": JUDGE_MODEL if use_judge else None})
            cf2.write(json.dumps(row, ensure_ascii=False) + "\n")
            cf2.flush()
            print(f"[P2 {i}/{len(gen_rows)}] {row['subset']} | {row['question_id']} -> corr={jp.get('answer_correctness') if jp else None} rel={jp.get('answer_relevance') if jp else None} faith={jp.get('faithfulness') if jp else None} ({jms/1000:.1f}s)", flush=True)
    print(f"Phase 2 done in {(time.perf_counter()-t_p2)/60:.1f} min.", flush=True)

    # Save outputs
    (OUT / "answer_eval_v2_per_question.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in gen_rows),
        encoding="utf-8",
    )
    sums = [
        summarize([r for r in gen_rows if r["subset"] == "unseen_v2"], "unseen_v2"),
        summarize([r for r in gen_rows if r["subset"] == "fv_regression_7"], "fv_regression_7"),
    ]
    with (OUT / "answer_metrics_v2_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sums[0].keys()))
        w.writeheader()
        w.writerows(sums)

    # Detailed markdown views
    for subset, fname, title in [
        ("fv_regression_7", "v2_regression_check.md", "v2 Verification Check on the 7 Historical False-Verified Cases"),
        ("unseen_v2", "unseen_v2_answers.md", "v2 Live Answers & Independent Judge Scores on Unseen 30-Question Set"),
    ]:
        lines = [f"# {title}", "", f"Pipeline: `G_v2_attach` | Generator: `{GEN_MODEL}` | Judge: `{JUDGE_MODEL}`", ""]
        for r in [x for x in gen_rows if x["subset"] == subset]:
            j = r.get("judge") or {}
            lines += [
                f"## {r['question_id']} [{r['question_category']} | {r['answerability_label']}]",
                f"**Question:** {r['question_text']}",
                f"**Badge:** `{r['verification_status']}` | **Cited:** {', '.join(r['cited_files']) or '(none)'} | **Latency:** {r['gen_total_ms']/1000:.2f}s | **In tok:** {r['input_tokens_est']:.0f}",
                f"**Judge:** corr={j.get('answer_correctness')} rel={j.get('answer_relevance')} faith={j.get('faithfulness')} unsup={j.get('unsupported_claims_count')} ok={j.get('behavior_ok')} — _{j.get('rationale', '')}_",
                "",
                r["answer"].strip(),
                "",
            ]
        (OUT / fname).write_text("\n".join(lines), encoding="utf-8")

    print("\n=== V2 ANSWER SUMMARY ===")
    for s in sums:
        print(json.dumps(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
