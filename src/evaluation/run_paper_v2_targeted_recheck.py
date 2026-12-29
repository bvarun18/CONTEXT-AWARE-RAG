"""Targeted live re-check after the _generate_multi_doc_comparison guard fix.

1. Re-runs Q068, Q072, U016, U025 with their exact G_v2_attach top-5 passages.
2. Runs unseen-document-format validation on firstreview2.docx (single-doc
   factual, methodology, unanswerable, missing-entity, partial comparison,
   and ambiguous) using dynamic chunking + attach expansion + llama3.2:3b.

Saves to data/evaluation/paper_eval_v2/targeted_recheck.json and .md.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.chunking.dynamic_chunker import ChunkingConfig, DynamicChunker
from src.generation.answer_generator import generate_answer
from src.retrieval.query_analyzer import detect_ambiguity, normalize_query_text
from src.retrieval.retriever import _expand_context

V1_DIR = ROOT / "data" / "evaluation" / "paper_eval_v1"
OUT = ROOT / "data" / "evaluation" / "paper_eval_v2"
GEN_MODEL = "llama3.2:3b"


def main() -> int:
    # 1. Re-check Q068, Q072, U016, U025
    targets = {"Q068", "Q072", "U016", "U025"}
    ret_map: dict[str, dict[str, Any]] = {}
    for line in (OUT / "retrieval_v2_per_question.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["experiment"] == "G_v2_attach" and r["question_id"] in targets:
            ret_map[r["question_id"]] = r

    q_lookup = {}
    for q in json.loads((V1_DIR / "dataset.json").read_text(encoding="utf-8")):
        q_lookup[q["question_id"]] = q
    for q in json.loads((OUT / "unseen_v2_dataset.json").read_text(encoding="utf-8")):
        q_lookup[q["question_id"]] = q

    results_recheck = []
    print("=== 1. Targeted Multi-Doc Guard Re-check ===", flush=True)
    for qid in ("Q068", "Q072", "U016", "U025"):
        item = q_lookup[qid]
        passages = ret_map[qid]["top5_passages"]
        t0 = time.perf_counter()
        res = generate_answer(
            question=item["question_text"],
            top_k=5,
            candidate_k=30,
            model=GEN_MODEL,
            verifier_model=GEN_MODEL,
            retrieved_chunks=passages,
            expand_context=False,
        )
        dt = time.perf_counter() - t0
        cited = list(dict.fromkeys(str(s.get("file_name") or "") for s in (res.get("sources") or []) if s.get("file_name")))
        entry = {
            "question_id": qid,
            "question_text": item["question_text"],
            "verification_status": res.get("verification_status"),
            "answer_verified": bool(res.get("answer_verified")),
            "cited_files": cited,
            "missing_subjects": res.get("missing_subjects") or [],
            "latency_s": round(dt, 2),
            "answer": res.get("answer", ""),
        }
        results_recheck.append(entry)
        print(f"  {qid}: status={entry['verification_status']} verified={entry['answer_verified']} cited={cited} missing={entry['missing_subjects']} ({dt:.1f}s)", flush=True)

    # 2. Unseen document-format validation on firstreview2.docx
    print("\n=== 2. Unseen Document-Format Validation (firstreview2.docx) ===", flush=True)
    rev_records = [json.loads(l) for l in (V1_DIR / "records_review.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rev_chunks = DynamicChunker(ChunkingConfig()).chunk_records(rev_records)
    # Build in-memory FAISS index via retrieve helpers
    import faiss
    import numpy as np
    from src.ingestion.vector_index import MODEL_NAME, _get_embedding_model
    from rank_bm25 import BM25Okapi
    from src.retrieval.cross_encoder_reranker import rerank_with_cross_encoder
    from src.retrieval.evidence_selection import is_document_level_query, question_facets, select_passages
    from src.retrieval.retriever import _merge_candidates, _tokenize

    model = _get_embedding_model(MODEL_NAME)
    vecs = np.asarray(model.encode([str(c.get("context_text") or c.get("text") or "") for c in rev_chunks], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
    idx = faiss.IndexFlatIP(vecs.shape[1])
    idx.add(vecs)
    bm25 = BM25Okapi([_tokenize(str(c.get("context_text") or c.get("text") or "")) or ["__empty__"] for c in rev_chunks])

    def rev_retrieve(q: str) -> list[dict[str, Any]]:
        qv = np.asarray(model.encode([q], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
        sc, ids = idx.search(qv, min(15, len(rev_chunks)))
        dense = [dict(rev_chunks[int(i)], faiss_score=float(s), retrieval_method="dense") for s, i in zip(sc[0], ids[0]) if i >= 0]
        bscores = bm25.get_scores(_tokenize(q))
        lex_ids = sorted(range(len(rev_chunks)), key=lambda i: (-float(bscores[i]), i))
        lex = [dict(rev_chunks[i], bm25_retrieval_score=float(bscores[i]), retrieval_method="bm25") for i in lex_ids[:15] if bscores[i] > 0]
        rr = rerank_with_cross_encoder(q, _merge_candidates(dense, lex))
        sel = select_passages(question_facets(q), [rr], limit=5, balance_documents=is_document_level_query(q))
        return _expand_context(sel, rev_chunks, query=q, neighbors=1, same_section_only=True, similarity_threshold=0.35, model_name=MODEL_NAME, expansion_mode="attach", max_expansion_tokens=220, selective_expansion=True)

    rev_tests = [
        ("D01", "single_doc_factual", "What accuracy percentage did our system achieve?", "answer_grounded_no_fake_number"),
        ("D02", "methodology", "How does hybrid retrieval work in our proposed system?", "answer_grounded_with_citation"),
        ("D03", "missing_named_entity", "Give about ChatGPT", "abstained"),
        ("D04", "partially_answerable", "How is ChatGPT different from this project?", "partial"),
        ("D05", "ambiguous", "explain this", "clarification_needed"),
        ("D06", "unanswerable", "What is the capital of Japan?", "abstained"),
    ]
    results_docx = []
    for tid, cat, qtext, expect in rev_tests:
        t0 = time.perf_counter()
        clar = detect_ambiguity(normalize_query_text(qtext))
        if clar:
            entry = {
                "id": tid, "category": cat, "question": qtext, "expected": expect,
                "verification_status": "clarification_needed", "answer_verified": False,
                "expanded_anchors": 0, "latency_s": round(time.perf_counter() - t0, 2), "answer": clar,
            }
        else:
            passages = rev_retrieve(qtext)
            res = generate_answer(
                question=qtext, top_k=5, candidate_k=30, model=GEN_MODEL,
                verifier_model=GEN_MODEL, retrieved_chunks=passages, expand_context=False,
            )
            entry = {
                "id": tid, "category": cat, "question": qtext, "expected": expect,
                "verification_status": res.get("verification_status"),
                "answer_verified": bool(res.get("answer_verified")),
                "expanded_anchors": sum(1 for p in passages if p.get("expanded_context")),
                "cited_files": list(dict.fromkeys(str(s.get("file_name") or "") for s in (res.get("sources") or []) if s.get("file_name"))),
                "latency_s": round(time.perf_counter() - t0, 2),
                "answer": res.get("answer", ""),
            }
        results_docx.append(entry)
        print(f"  {tid} ({cat}): status={entry['verification_status']} expected={expect} exp_anc={entry['expanded_anchors']} ({entry['latency_s']:.1f}s)", flush=True)

    payload = {"multidoc_guard_recheck": results_recheck, "unseen_docx_validation": results_docx}
    (OUT / "targeted_recheck.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = ["# Targeted Verification Re-check & Unseen DOCX Validation (`paper_eval_v2`)", "", "## 1. Multi-Doc Guard Re-check (`Q068`, `Q072`, `U016`, `U025`)", ""]
    for e in results_recheck:
        md += [
            f"### {e['question_id']} — `{e['verification_status']}` (`verified={e['answer_verified']}`)",
            f"**Question:** {e['question_text']}  ",
            f"**Cited:** {', '.join(e['cited_files']) or '(none)'} | **Missing:** {', '.join(e['missing_subjects']) or '(none)'} | **Latency:** {e['latency_s']}s",
            "", e["answer"].strip(), "",
        ]
    md += ["## 2. Unseen Document-Format Validation (`firstreview2.docx`)", ""]
    for e in results_docx:
        md += [
            f"### {e['id']} [{e['category']}] — `{e['verification_status']}` (expected `{e['expected']}`, expanded anchors `{e['expanded_anchors']}`)",
            f"**Question:** {e['question']}  ",
            "", e["answer"].strip(), "",
        ]
    (OUT / "targeted_recheck.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\nSaved targeted_recheck.json and targeted_recheck.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
