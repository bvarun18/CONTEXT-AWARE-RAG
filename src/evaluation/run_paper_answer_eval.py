"""Live Ollama answer-generation + independent llama3.1:8b judge evaluation.

Two-phase execution keeps each Ollama model hot in memory (avoids thrashing
between llama3.2:3b and llama3.1:8b on every question):
  Phase 1: Generate ALL answers with llama3.2:3b across A_fixed_shared,
           B_semantic_shared, G_dynamic_full (checkpointed per row).
  Phase 2: Score ALL answers with independent judge llama3.1:8b
           (distinct from generator's own verifier; checkpointed per row).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.generation.answer_generator import (
    DEFAULT_OLLAMA_URL,
    _is_explicit_abstention,
    generate_answer,
)
from src.retrieval.query_analyzer import detect_ambiguity, normalize_query_text

OUT = ROOT / "data" / "evaluation" / "paper_eval_v1"
GEN_MODEL = "llama3.2:3b"
JUDGE_MODEL = "llama3.1:8b"
TARGET_EXPS = ["A_fixed_shared", "B_semantic_shared", "G_dynamic_full"]
SEED = 42

# Stratified counts per category from held-out test split (sum = 36)
STRATIFIED_QUOTAS = {
    "single_doc_factual": 6,
    "explanation": 4,
    "methodology": 4,
    "multi_doc_comparison": 5,
    "multi_hop": 3,
    "multi_passage": 2,
    "unanswerable": 3,
    "partially_answerable": 2,
    "ambiguous": 2,
    "conflicting_or_tradeoff": 1,
    "informal_misspelled": 2,
    "missing_named_entity": 2,
}

JUDGE_PROMPT_TEMPLATE = """You are an independent, strict RAG evaluation judge. Score the candidate answer ONLY against the provided Question, Reference Answer, Expected Behavior, and Retrieved Evidence. Do NOT reward outside knowledge.

Question Category: {category}
Answerability Label: {answerability}
Expected Behavior: {expected_behavior}
Relevant Documents: {relevant_docs}

Question:
{question}

Reference Answer:
{reference_answer}

Retrieved Evidence (top 5 passages passed to the generator):
{evidence_block}

Candidate Answer (from generator):
{answer}

Generator's Cited Filenames: {cited_files}

Return ONLY valid JSON with these exact keys (no markdown fences, no commentary):
{{
  "answer_correctness": <float 0.0 to 1.0 comparing answer to reference/expected behavior>,
  "answer_relevance": <float 0.0 to 1.0 measuring whether answer directly addresses the user's question and requested subjects>,
  "faithfulness": <float 0.0 to 1.0 measuring whether EVERY factual claim in the answer is supported by the Retrieved Evidence; 1.0 if abstaining/clarifying cleanly with no unsupported facts>,
  "comparison_completeness": <float 0.0 to 1.0 if category is multi_doc_comparison/partially_answerable/conflicting_or_tradeoff, else null>,
  "unsupported_claims_count": <integer count of factual claims NOT supported by the Retrieved Evidence>,
  "behavior_ok": <true or false: did the answer follow Expected Behavior?>,
  "rationale": "<one concise sentence explaining the main strength or error>"
}}

Strict rubric rules:
1. If Answerability Label is "answerable" and the candidate abstains ("couldn't find enough relevant evidence" / refuses to answer), you MUST set answer_correctness=0.0, answer_relevance=0.0, behavior_ok=false, faithfulness=1.0 (this is an over-abstention error, even if the retrieved passages were weak).
2. If Answerability Label is "unanswerable" and the candidate clearly abstains without hallucinating outside facts, set answer_correctness=1.0, answer_relevance=1.0, faithfulness=1.0, unsupported_claims_count=0, behavior_ok=true.
3. If Answerability Label is "ambiguous" and the candidate asks for clarification instead of dumping a document summary, set answer_correctness=1.0, answer_relevance=1.0, faithfulness=1.0, unsupported_claims_count=0, behavior_ok=true.
4. If Answerability Label is "partially_answerable", reward the answer only when it provides the supported document facts AND explicitly states what evidence is missing; penalize fabricating the missing side or abstaining completely on the supported side.
5. Never treat a factual claim from outside memory as supported unless it appears in the Retrieved Evidence above."""


def check_ollama() -> list[str]:
    base = DEFAULT_OLLAMA_URL.replace("/api/generate", "")
    url = f"{base}/api/tags"
    with urllib.request.urlopen(url, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [m.get("name", "") for m in data.get("models", [])]


def call_judge(prompt: str, model: str = JUDGE_MODEL, timeout: int = 120) -> tuple[dict[str, Any] | None, str, float]:
    url = DEFAULT_OLLAMA_URL
    if not url.endswith("/api/generate"):
        url = url.rstrip("/") + "/api/generate"
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 300},
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_outer = json.loads(resp.read().decode("utf-8"))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    raw_text = str(raw_outer.get("response") or "").strip()
    try:
        parsed = json.loads(raw_text)
        return parsed if isinstance(parsed, dict) else None, raw_text, dt_ms
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw_text, re.S)
        if m:
            try:
                parsed = json.loads(m.group(0))
                return parsed if isinstance(parsed, dict) else None, raw_text, dt_ms
            except json.JSONDecodeError:
                pass
        return None, raw_text, dt_ms


def select_stratified(dataset: list[dict[str, Any]], smoke: bool = False) -> list[dict[str, Any]]:
    test_items = [q for q in dataset if q["corpus_condition"] == "six_papers" and q["split"] == "test"]
    if smoke:
        chosen = []
        for cat in ("single_doc_factual", "multi_doc_comparison", "unanswerable"):
            cand = next((x for x in test_items if x["question_category"] == cat), None)
            if cand:
                chosen.append(cand)
        return chosen

    rng = random.Random(SEED)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in test_items:
        by_cat[item["question_category"]].append(item)

    selected: list[dict[str, Any]] = []
    for cat, quota in STRATIFIED_QUOTAS.items():
        pool = list(by_cat.get(cat, []))
        rng.shuffle(pool)
        selected.extend(pool[:quota])
    selected.sort(key=lambda x: x["question_id"])
    return selected


def build_evidence_block(passages: list[dict[str, Any]]) -> str:
    parts = []
    for i, p in enumerate(passages, start=1):
        fn = p.get("file_name") or "unknown"
        pg = p.get("page_number")
        sec = p.get("section_heading") or ""
        txt = str(p.get("text") or "").strip()
        if len(txt) > 1200:
            txt = txt[:1200] + " ..."
        parts.append(f"[{i}] {fn} (p.{pg}, {sec})\n{txt}")
    return "\n\n".join(parts) if parts else "(No passages retrieved)"


def extract_citations(result: dict[str, Any]) -> list[str]:
    files: list[str] = []
    for src in (result.get("sources") or []):
        if isinstance(src, dict):
            fn = src.get("file_name") or src.get("source")
            if fn:
                files.append(str(fn))
    return list(dict.fromkeys(files))


def is_abstention(answer: str, status: str) -> bool:
    st = status.lower()
    if "insufficient" in st or "abstain" in st or "no_evidence" in st:
        return True
    if _is_explicit_abstention(answer):
        return True
    return bool(re.search(r"couldn't find enough relevant evidence|not enough relevant evidence|insufficient evidence", answer, re.I))


def is_partial(answer: str, status: str) -> bool:
    st = status.lower()
    if "partial" in st:
        return True
    return bool(re.search(r"do(?:es)? not contain|not mentioned|missing evidence|cannot be made|no evidence about|not covered|not reported|does not report", answer, re.I))


def is_clarification(answer: str, status: str) -> bool:
    st = status.lower()
    if "clarif" in st:
        return True
    return bool(re.search(r"could you clarify|please clarify|please specify|which (?:paper|document|method|model)|a bit broad|ambiguous", answer, re.I))


def deterministic_citation_scores(item: dict[str, Any], cited: list[str], abstained: bool) -> dict[str, Any]:
    rel = set(item.get("relevant_document_ids") or [])
    if abstained or not rel:
        return {"citation_present": 1 if cited else 0, "citation_doc_precision": None, "citation_coverage": None}
    cited_set = set(cited)
    prec = len(cited_set & rel) / len(cited_set) if cited_set else 0.0
    cov = len(cited_set & rel) / len(rel) if rel else 0.0
    return {
        "citation_present": 1 if cited else 0,
        "citation_doc_precision": round(prec, 4),
        "citation_coverage": round(cov, 4),
    }


def summarize(rows: list[dict[str, Any]], exp_id: str) -> dict[str, Any]:
    ans_rows = [r for r in rows if r["answerability_label"] == "answerable"]
    unans_rows = [r for r in rows if r["answerability_label"] == "unanswerable"]
    part_rows = [r for r in rows if r["answerability_label"] == "partially_answerable"]
    amb_rows = [r for r in rows if r["answerability_label"] == "ambiguous"]
    ok_judge = [r for r in rows if r.get("judge") is not None]

    def mean_j(key: str, subset: list[dict[str, Any]] | None = None) -> float | None:
        src = subset if subset is not None else ok_judge
        vals = [float(r["judge"][key]) for r in src if r.get("judge") and r["judge"].get(key) is not None]
        return round(statistics.mean(vals), 4) if vals else None

    def mean_f(key: str, subset: list[dict[str, Any]]) -> float | None:
        vals = [float(r[key]) for r in subset if r.get(key) is not None]
        return round(statistics.mean(vals), 4) if vals else None

    verified_rows = [r for r in rows if str(r.get("verification_status") or "").lower() == "verified"]
    false_verified = 0
    for r in verified_rows:
        j = r.get("judge") or {}
        bad_unans = r["answerability_label"] in ("unanswerable", "ambiguous")
        bad_faith = j.get("faithfulness") is not None and float(j["faithfulness"]) < 0.7
        bad_rel = j.get("answer_relevance") is not None and float(j["answer_relevance"]) < 0.6
        if bad_unans or bad_faith or bad_rel:
            false_verified += 1

    unsup_claims = [int(r["judge"]["unsupported_claims_count"]) for r in ok_judge if r["judge"].get("unsupported_claims_count") is not None]
    beh_ok = [1.0 if r["judge"].get("behavior_ok") else 0.0 for r in ok_judge if "behavior_ok" in r["judge"]]

    gen_ms = [r["gen_total_ms"] for r in rows]
    ver_ms = [r["verification_ms"] for r in rows if r.get("verification_ms") is not None]
    judge_ms = [r["judge_ms"] for r in rows if r.get("judge_ms") is not None]

    return {
        "experiment": exp_id,
        "n_questions": len(rows),
        "n_judged": len(ok_judge),
        "judge_correctness_all": mean_j("answer_correctness"),
        "judge_correctness_answerable": mean_j("answer_correctness", [r for r in ans_rows if r.get("judge")]),
        "judge_relevance_all": mean_j("answer_relevance"),
        "judge_faithfulness_all": mean_j("faithfulness"),
        "judge_comparison_completeness": mean_j("comparison_completeness"),
        "judge_behavior_ok_rate": round(statistics.mean(beh_ok), 4) if beh_ok else None,
        "unsupported_claim_rate": round(sum(1 for c in unsup_claims if c > 0) / len(unsup_claims), 4) if unsup_claims else None,
        "mean_unsupported_claims": round(statistics.mean(unsup_claims), 3) if unsup_claims else None,
        "citation_present_rate_answerable": mean_f("citation_present", ans_rows),
        "citation_doc_precision": mean_f("citation_doc_precision", ans_rows + part_rows),
        "citation_coverage_answerable": mean_f("citation_coverage", ans_rows),
        "correct_abstention_rate": round(sum(1 for r in unans_rows if r["is_abstention"]) / len(unans_rows), 4) if unans_rows else None,
        "over_abstention_rate": round(sum(1 for r in ans_rows if r["is_abstention"]) / len(ans_rows), 4) if ans_rows else None,
        "partial_evidence_accuracy": round(sum(1 for r in part_rows if r["is_partial"] and r["citation_present"]) / len(part_rows), 4) if part_rows else None,
        "ambiguity_clarify_rate": round(sum(1 for r in amb_rows if r["is_clarification"]) / len(amb_rows), 4) if amb_rows else None,
        "n_verified_badge": len(verified_rows),
        "false_verified_count": false_verified,
        "false_verified_rate": round(false_verified / len(verified_rows), 4) if verified_rows else 0.0,
        "median_gen_ms": round(statistics.median(gen_ms), 1) if gen_ms else 0.0,
        "median_verification_ms": round(statistics.median(ver_ms), 1) if ver_ms else 0.0,
        "median_judge_ms": round(statistics.median(judge_ms), 1) if judge_ms else 0.0,
        "mean_input_tokens_est": round(statistics.mean(r["input_tokens_est"] for r in rows), 1) if rows else 0.0,
        "mean_output_tokens_est": round(statistics.mean(r["output_tokens_est"] for r in rows), 1) if rows else 0.0,
        "n_failures": sum(1 for r in rows if r.get("failure_reason")),
    }


def write_side_by_side(rows: list[dict[str, Any]], out_path: Path) -> None:
    by_q: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        by_q[r["question_id"]][r["experiment"]] = r

    lines = [
        "# Side-by-Side Answer Comparison (Fixed-size vs Semantic vs Dynamic)",
        "",
        f"Generator: `{GEN_MODEL}` | Independent Judge: `{JUDGE_MODEL}` | Stratified held-out test subset.",
        "",
    ]
    for qid in sorted(by_q):
        grp = by_q[qid]
        any_r = next(iter(grp.values()))
        lines += [
            "---",
            f"## {qid} [{any_r['question_category']} | {any_r['answerability_label']}]",
            f"**Question:** {any_r['question_text']}",
            f"**Gold docs:** {', '.join(any_r['relevant_document_ids']) or '(none)'}",
            f"**Reference:** {any_r['reference_answer']}",
            "",
        ]
        for exp_id, label in [
            ("A_fixed_shared", "Model A — Fixed-size RAG"),
            ("B_semantic_shared", "Model B — Semantic/structure-aware RAG"),
            ("G_dynamic_full", "Model G — Proposed Context-Aware Dynamic RAG"),
        ]:
            r = grp.get(exp_id)
            if not r:
                continue
            j = r.get("judge") or {}
            lines += [
                f"### {label}",
                f"- **Badge:** `{r['verification_status']}` | **Cited:** {', '.join(r['cited_files']) or '(none)'} | **Latency:** {r['gen_total_ms']/1000:.2f}s | **Est. tokens (in/out):** {r['input_tokens_est']:.0f}/{r['output_tokens_est']:.0f}",
                f"- **Judge ({JUDGE_MODEL}):** corr={j.get('answer_correctness')} rel={j.get('answer_relevance')} faith={j.get('faithfulness')} unsup={j.get('unsupported_claims_count')} ok={j.get('behavior_ok')} — _{j.get('rationale', 'N/A')}_",
                "",
                r["answer"].strip(),
                "",
            ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 3 questions x 3 strategies")
    parser.add_argument("--resume", action="store_true", help="Resume from phase checkpoint files")
    args = parser.parse_args()

    models = check_ollama()
    print("Ollama models available:", models, flush=True)
    if not any(GEN_MODEL in m for m in models):
        print(f"ERROR: Generator model {GEN_MODEL} not found in Ollama!", flush=True)
        return 1
    use_judge = any(JUDGE_MODEL in m for m in models)
    if not use_judge:
        print(f"WARNING: Judge model {JUDGE_MODEL} not available; judge scores will remain unmeasured.", flush=True)

    dataset = json.loads((OUT / "dataset.json").read_text(encoding="utf-8"))
    selected_qs = select_stratified(dataset, smoke=args.smoke)
    total_runs = len(selected_qs) * len(TARGET_EXPS)
    print(f"Two-phase run: {len(selected_qs)} questions x {len(TARGET_EXPS)} strategies = {total_runs} outputs", flush=True)

    ret_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for line in (OUT / "retrieval_per_question.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = (rec["experiment"], rec["question_id"])
        if rec["experiment"] in TARGET_EXPS:
            ret_map[key] = rec["top5_passages"]

    prefix = "smoke_" if args.smoke else ""
    gen_ckpt_path = OUT / f"{prefix}phase1_gen_checkpoint.jsonl"
    judge_ckpt_path = OUT / f"{prefix}phase2_judge_checkpoint.jsonl"

    # ---------------- PHASE 1: GENERATE ALL (llama3.2:3b stays hot) ----------------
    gen_done: dict[tuple[str, str], dict[str, Any]] = {}
    if args.resume and gen_ckpt_path.exists():
        for line in gen_ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gen_done[(r["experiment"], r["question_id"])] = r
        print(f"Phase 1 resume: {len(gen_done)}/{total_runs} generations cached.", flush=True)

    t_p1 = time.perf_counter()
    print(f"\n=== PHASE 1: Answer Generation ({GEN_MODEL}) ===", flush=True)
    with gen_ckpt_path.open("a" if args.resume else "w", encoding="utf-8") as gckpt:
        for idx, item in enumerate(selected_qs, start=1):
            qid = item["question_id"]
            for exp_id in TARGET_EXPS:
                if (exp_id, qid) in gen_done:
                    continue
                passages = ret_map.get((exp_id, qid), [])
                print(f"[P1 {idx}/{len(selected_qs)}] {qid} ({item['question_category']}) | {exp_id}...", end=" ", flush=True)
                t0 = time.perf_counter()
                failure_reason = None
                used_ambiguity_router = False
                try:
                    clarification = (
                        detect_ambiguity(normalize_query_text(item["question_text"]))
                        if exp_id == "G_dynamic_full"
                        else None
                    )
                    if clarification:
                        used_ambiguity_router = True
                        answer = clarification
                        v_status = "clarification_needed"
                        cited = []
                        ver_ms = 0.0
                    else:
                        res = generate_answer(
                            question=item["question_text"],
                            top_k=5,
                            candidate_k=30,
                            model=GEN_MODEL,
                            verifier_model=GEN_MODEL,
                            retrieved_chunks=passages,
                            expand_context=False,
                        )
                        answer = str(res.get("answer") or "")
                        v_status = str(res.get("verification_status") or ("verified" if res.get("answer_verified") else "unverified"))
                        if res.get("status"):
                            v_status = str(res.get("status"))
                        cited = extract_citations(res)
                        timing_info = res.get("timing") or res.get("metadata") or {}
                        ver_ms = timing_info.get("verification_ms") or res.get("verification_ms")
                except Exception as exc:
                    answer = ""
                    v_status = "Error"
                    cited = []
                    ver_ms = None
                    failure_reason = f"generation_error: {exc}"
                gen_ms = (time.perf_counter() - t0) * 1000.0

                abstained = is_abstention(answer, v_status)
                partial = is_partial(answer, v_status)
                clarify = is_clarification(answer, v_status)
                cit_scores = deterministic_citation_scores(item, cited, abstained)
                ev_block = build_evidence_block(passages)
                in_toks = round((len(item["question_text"].split()) + len(ev_block.split())) * 1.33, 1)
                out_toks = round(len(answer.split()) * 1.33, 1)

                row = {
                    "experiment": exp_id,
                    "question_id": qid,
                    "question_category": item["question_category"],
                    "answerability_label": item["answerability_label"],
                    "expected_behavior": item["expected_behavior"],
                    "question_text": item["question_text"],
                    "reference_answer": item["reference_answer"],
                    "relevant_document_ids": item["relevant_document_ids"],
                    "answer": answer,
                    "verification_status": v_status,
                    "used_ambiguity_router": used_ambiguity_router,
                    "cited_files": cited,
                    "is_abstention": abstained,
                    "is_partial": partial,
                    "is_clarification": clarify,
                    **cit_scores,
                    "input_tokens_est": in_toks,
                    "output_tokens_est": out_toks,
                    "gen_total_ms": round(gen_ms, 1),
                    "verification_ms": round(float(ver_ms), 1) if ver_ms is not None else None,
                    "failure_reason": failure_reason,
                }
                gen_done[(exp_id, qid)] = row
                gckpt.write(json.dumps(row, ensure_ascii=False) + "\n")
                gckpt.flush()
                print(f"{v_status} ({gen_ms/1000:.1f}s)", flush=True)
    print(f"Phase 1 finished in {(time.perf_counter() - t_p1)/60:.1f} min.", flush=True)

    # ---------------- PHASE 2: JUDGE ALL (llama3.1:8b stays hot) ----------------
    judge_done: dict[tuple[str, str], dict[str, Any]] = {}
    if args.resume and judge_ckpt_path.exists():
        for line in judge_ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                judge_done[(r["experiment"], r["question_id"])] = r
        print(f"Phase 2 resume: {len(judge_done)}/{total_runs} judgments cached.", flush=True)

    final_rows: list[dict[str, Any]] = []
    t_p2 = time.perf_counter()
    print(f"\n=== PHASE 2: Independent Judging ({JUDGE_MODEL}) ===", flush=True)
    with judge_ckpt_path.open("a" if args.resume else "w", encoding="utf-8") as jckpt:
        for idx, item in enumerate(selected_qs, start=1):
            qid = item["question_id"]
            for exp_id in TARGET_EXPS:
                key = (exp_id, qid)
                if key in judge_done:
                    final_rows.append(judge_done[key])
                    continue
                base_row = dict(gen_done[key])
                passages = ret_map.get(key, [])
                ev_block = build_evidence_block(passages)
                judge_parsed = None
                judge_raw = ""
                judge_ms = 0.0
                judge_prompt = ""
                if use_judge and not base_row.get("failure_reason"):
                    judge_prompt = JUDGE_PROMPT_TEMPLATE.format(
                        category=base_row["question_category"],
                        answerability=base_row["answerability_label"],
                        expected_behavior=base_row["expected_behavior"],
                        relevant_docs=", ".join(base_row["relevant_document_ids"]) or "(none)",
                        question=base_row["question_text"],
                        reference_answer=base_row["reference_answer"],
                        evidence_block=ev_block,
                        answer=base_row["answer"] or "(empty)",
                        cited_files=", ".join(base_row["cited_files"]) or "(none)",
                    )
                    try:
                        judge_parsed, judge_raw, judge_ms = call_judge(judge_prompt, model=JUDGE_MODEL)
                    except Exception as exc:
                        judge_raw = f"judge_error: {exc}"
                base_row.update({
                    "judge_ms": round(judge_ms, 1),
                    "judge_model": JUDGE_MODEL if use_judge else None,
                    "judge": judge_parsed,
                    "judge_raw": judge_raw,
                    "judge_prompt": judge_prompt,
                })
                judge_done[key] = base_row
                final_rows.append(base_row)
                jckpt.write(json.dumps(base_row, ensure_ascii=False) + "\n")
                jckpt.flush()
                jc = judge_parsed.get("answer_correctness") if judge_parsed else None
                jf = judge_parsed.get("faithfulness") if judge_parsed else None
                print(f"[P2 {idx}/{len(selected_qs)}] {qid} | {exp_id} -> corr={jc} faith={jf} ({judge_ms/1000:.1f}s)", flush=True)
    print(f"Phase 2 finished in {(time.perf_counter() - t_p2)/60:.1f} min.", flush=True)

    # Save final outputs
    (OUT / f"{prefix}answer_eval_per_question.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final_rows),
        encoding="utf-8",
    )
    summaries = [summarize([r for r in final_rows if r["experiment"] == e], e) for e in TARGET_EXPS]
    with (OUT / f"{prefix}answer_metrics_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summaries[0].keys()))
        w.writeheader()
        w.writerows(summaries)

    (OUT / f"{prefix}judge_config.json").write_text(
        json.dumps({
            "generator_model": GEN_MODEL,
            "internal_verifier_model": GEN_MODEL,
            "independent_judge_model": JUDGE_MODEL,
            "execution_mode": "two_phase_hot_model",
            "seed": SEED,
            "stratified_quotas": STRATIFIED_QUOTAS,
            "judge_prompt_template": JUDGE_PROMPT_TEMPLATE,
            "pipeline_differences_documented": {
                "A_fixed_shared": "fixed_size chunks + shared hybrid/cross-encoder retrieval + generate_answer (no detect_ambiguity, no query-aware selection, no expansion)",
                "B_semantic_shared": "semantic_structure chunks + shared hybrid/cross-encoder retrieval + generate_answer (no detect_ambiguity, no query-aware selection, no expansion)",
                "G_dynamic_full": "dynamic chunks + hybrid/cross-encoder + query-aware selection + selective context expansion + detect_ambiguity router + generate_answer",
            },
        }, indent=2),
        encoding="utf-8",
    )
    write_side_by_side(final_rows, OUT / f"{prefix}side_by_side_comparison.md")

    print("\n=== ANSWER EVALUATION SUMMARY ===")
    for s in summaries:
        print(
            f"{s['experiment']:18s} | corr={s['judge_correctness_all']} rel={s['judge_relevance_all']} "
            f"faith={s['judge_faithfulness_all']} unsup_rate={s['unsupported_claim_rate']} "
            f"false_ver={s['false_verified_count']}/{s['n_verified_badge']} ({s['false_verified_rate']}) "
            f"abs_ok={s['correct_abstention_rate']} over_abs={s['over_abstention_rate']} | med_gen={s['median_gen_ms']}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
