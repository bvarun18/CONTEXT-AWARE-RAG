"""Reproducible chunking, retrieval, ablation, and efficiency evaluation.

Outputs under data/evaluation/paper_eval_v1/:
  - indexes/{fixed_size,semantic_structure,dynamic,dynamic_plus_review}.*
  - chunk_stats.csv
  - efficiency_build.csv
  - retrieval_per_question.jsonl
  - retrieval_metrics_all.csv
  - retrieval_metrics_test.csv
  - retrieval_metrics_dev.csv
  - ablation_metrics.csv
  - retrieval_by_category_test.csv
  - bootstrap_cis.json
  - config.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.chunking.dynamic_chunker import ChunkingConfig, DynamicChunker
from src.chunking.fixed_size_chunker import fixed_size_chunk_records
from src.chunking.semantic_structure_chunker import SemanticStructureChunker, SemanticStructureConfig
from src.ingestion.vector_index import MODEL_NAME, _get_embedding_model
from src.retrieval.cross_encoder_reranker import rerank_with_cross_encoder
from src.retrieval.evidence_selection import is_document_level_query, question_facets, select_passages
from src.retrieval.reranker import rerank_candidates
from src.retrieval.retriever import _expand_context, _merge_candidates, _tokenize

OUT = ROOT / "data" / "evaluation" / "paper_eval_v1"
IDX_DIR = OUT / "indexes"

CANDIDATE_K = 30
FINAL_K = 10
CONTEXT_NEIGHBORS = 1
CONTEXT_SIM_THRESHOLD = 0.35
SEED = 42
BOOTSTRAP_SAMPLES = 2000

EXPERIMENTS = [
    ("A_fixed_shared", "fixed_size", True, True, False, False),
    ("B_semantic_shared", "semantic_structure", True, True, False, False),
    ("C_dynamic_shared", "dynamic", True, True, False, False),
    ("D_dynamic_no_rerank", "dynamic", True, False, True, False),
    ("E_dynamic_no_bm25", "dynamic", False, True, True, False),
    ("F_dynamic_no_expand", "dynamic", True, True, True, False),
    ("G_dynamic_full", "dynamic", True, True, True, True),
]


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).casefold().strip()


def est_tokens(text: str) -> float:
    return len(str(text or "").split()) * 1.33


def percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = (len(s) - 1) * pct
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def load_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_index_with_timing(
    name: str,
    chunks: list[dict[str, Any]],
    chunk_seconds: float,
    model: Any,
    force: bool = False,
) -> dict[str, Any]:
    IDX_DIR.mkdir(parents=True, exist_ok=True)
    chunk_path = IDX_DIR / f"{name}.jsonl"
    idx_path = IDX_DIR / f"{name}.index"
    meta_path = IDX_DIR / f"{name}.json"

    chunk_path.write_text(
        "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks),
        encoding="utf-8",
    )

    embed_s = 0.0
    index_s = 0.0
    if force or not (idx_path.exists() and meta_path.exists()):
        texts = [str(c.get("context_text") or c.get("text") or "") for c in chunks]
        t0 = time.perf_counter()
        vecs = model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vecs = np.asarray(vecs, dtype=np.float32)
        embed_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        faiss.write_index(index, str(idx_path))
        meta_path.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
        index_s = time.perf_counter() - t1

    wcs = [len(str(c.get("text") or "").split()) for c in chunks]
    one_word = sum(1 for w in wcs if w <= 1)
    under_40 = sum(1 for w in wcs if w < 40)
    over_300 = sum(1 for w in wcs if w > 300)
    empty_heading = sum(1 for c in chunks if not str(c.get("section_heading") or "").strip())
    def _is_table(c: dict[str, Any]) -> bool:
        sm = (c.get("metadata") or {}).get("source_metadata")
        if isinstance(sm, dict):
            return sm.get("source") == "pdf_table"
        if isinstance(sm, list):
            return any(isinstance(x, dict) and x.get("source") == "pdf_table" for x in sm)
        return False

    table_chunks = sum(1 for c in chunks if _is_table(c))
    return {
        "strategy": name,
        "num_chunks": len(chunks),
        "total_words": sum(wcs),
        "mean_words": round(statistics.mean(wcs), 2) if wcs else 0.0,
        "median_words": round(statistics.median(wcs), 2) if wcs else 0.0,
        "p95_words": round(percentile([float(w) for w in wcs], 0.95), 2),
        "min_words": min(wcs) if wcs else 0,
        "max_words": max(wcs) if wcs else 0,
        "chunks_le_1w": one_word,
        "chunks_lt_40w": under_40,
        "chunks_gt_300w": over_300,
        "empty_heading_chunks": empty_heading,
        "table_chunks": table_chunks,
        "chunk_seconds": round(chunk_seconds, 4),
        "embed_seconds": round(embed_s, 4),
        "index_write_seconds": round(index_s, 4),
        "faiss_index_bytes": idx_path.stat().st_size,
        "metadata_json_bytes": meta_path.stat().st_size,
    }


class CachedRetriever:
    """Exact in-memory wrapper around repo retrieval functions for reproducible timing."""

    def __init__(self, name: str, model: Any):
        self.name = name
        self.model = model
        self.idx_path = IDX_DIR / f"{name}.index"
        self.meta_path = IDX_DIR / f"{name}.json"
        self.index = faiss.read_index(str(self.idx_path))
        self.chunks: list[dict[str, Any]] = json.loads(self.meta_path.read_text(encoding="utf-8"))
        tokenized = [
            _tokenize(str(c.get("context_text") or c.get("text") or "")) or ["__empty_document__"]
            for c in self.chunks
        ]
        self.bm25 = BM25Okapi(tokenized)

    def _dense(self, query: str, top_k: int) -> list[dict[str, Any]]:
        qv = self.model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )
        qv = np.asarray(qv, dtype=np.float32)
        k = min(top_k, len(self.chunks))
        scores, idxs = self.index.search(qv, k)
        out: list[dict[str, Any]] = []
        for rank, (sc, idx) in enumerate(zip(scores[0], idxs[0]), start=1):
            if idx < 0:
                continue
            c = dict(self.chunks[int(idx)])
            c["faiss_score"] = float(sc)
            c["dense_rank"] = rank
            c["retrieval_method"] = "dense"
            out.append(c)
        return out

    def _lexical(self, query: str, top_k: int) -> list[dict[str, Any]]:
        q_toks = _tokenize(query)
        if not q_toks:
            return []
        scores = self.bm25.get_scores(q_toks)
        ranked = sorted(range(len(self.chunks)), key=lambda i: (-float(scores[i]), i))
        out: list[dict[str, Any]] = []
        for i in ranked:
            sc = float(scores[i])
            if sc <= 0:
                break
            c = dict(self.chunks[i])
            c["bm25_retrieval_score"] = sc
            c["retrieval_method"] = "bm25"
            out.append(c)
            if len(out) >= top_k:
                break
        return out

    def run(
        self,
        question: str,
        *,
        hybrid: bool,
        use_cross_encoder: bool,
        query_aware: bool,
        expand_context: bool,
        final_k: int = FINAL_K,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        t_ret0 = time.perf_counter()
        dense = self._dense(question, CANDIDATE_K)
        if hybrid:
            lex = self._lexical(question, CANDIDATE_K)
            merged = _merge_candidates(dense, lex)
        else:
            merged = []
            for c in dense:
                cc = dict(c)
                cc["retrieval_methods"] = ["dense"]
                merged.append(cc)
        retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0

        t_rr0 = time.perf_counter()
        if use_cross_encoder:
            reranked = rerank_with_cross_encoder(query=question, candidates=merged)
        else:
            reranked = rerank_candidates(question, merged)
        rerank_ms = (time.perf_counter() - t_rr0) * 1000.0

        t_sel0 = time.perf_counter()
        if query_aware and reranked:
            facets = question_facets(question)
            doc_level = is_document_level_query(question)
            if len(facets) > 1:
                pools = []
                for f in facets:
                    fd = self._dense(f, CANDIDATE_K)
                    fl = self._lexical(f, CANDIDATE_K) if hybrid else []
                    fm = _merge_candidates(fd, fl) if hybrid else [dict(x, retrieval_methods=["dense"]) for x in fd]
                    fr = rerank_with_cross_encoder(query=f, candidates=fm) if use_cross_encoder else rerank_candidates(f, fm)
                    pools.append(fr)
                selected = select_passages(facets, pools, limit=final_k, balance_documents=doc_level)
            else:
                selected = select_passages(facets, [reranked], limit=final_k, balance_documents=doc_level)
            if len(selected) < final_k:
                seen = {(c.get("document_id"), c.get("chunk_id") or c.get("chunk_index")) for c in selected}
                for c in reranked:
                    k = (c.get("document_id"), c.get("chunk_id") or c.get("chunk_index"))
                    if k not in seen:
                        selected.append(c)
                        seen.add(k)
                    if len(selected) >= final_k:
                        break
        else:
            selected = reranked[:final_k]
        select_ms = (time.perf_counter() - t_sel0) * 1000.0

        t_exp0 = time.perf_counter()
        if expand_context and selected:
            selected_out = _expand_context(
                selected[:5],
                self.chunks,
                query=question,
                neighbors=CONTEXT_NEIGHBORS,
                same_section_only=True,
                similarity_threshold=CONTEXT_SIM_THRESHOLD,
                model_name=MODEL_NAME,
            )
            # Keep ranks 6-10 intact after top-5 expansion for consistent @10 reporting
            seen_ids = {str(c.get("chunk_id") or c.get("chunk_index")) for c in selected_out}
            for c in selected[5:]:
                cid = str(c.get("chunk_id") or c.get("chunk_index"))
                if cid not in seen_ids:
                    selected_out.append(c)
                    seen_ids.add(cid)
            final_chunks = selected_out
        else:
            final_chunks = selected
        expand_ms = (time.perf_counter() - t_exp0) * 1000.0

        timings = {
            "retrieval_ms": round(retrieval_ms, 3),
            "rerank_ms": round(rerank_ms, 3),
            "select_ms": round(select_ms, 3),
            "expand_ms": round(expand_ms, 3),
            "total_ms": round(retrieval_ms + rerank_ms + select_ms + expand_ms, 3),
        }
        return final_chunks, timings


def dcg(rels: list[int], k: int) -> float:
    return sum((r / math.log2(i + 2)) for i, r in enumerate(rels[:k]) if r > 0)


def ndcg_at_k(unique_docs: list[str], rel_set: set[str], k: int) -> float:
    if not rel_set:
        return 0.0
    rels = [1 if d in rel_set else 0 for d in unique_docs[:k]]
    ideal = [1] * min(len(rel_set), k)
    denom = dcg(ideal, k)
    return dcg(rels, k) / denom if denom > 0 else 0.0


def score_retrieval(item: dict[str, Any], chunks: list[dict[str, Any]]) -> dict[str, Any]:
    rel_docs = list(item.get("relevant_document_ids") or [])
    rel_set = set(rel_docs)
    gold_spans = list(item.get("gold_evidence_spans") or [])
    req_facts = [f for f in (item.get("required_evidence_facts") or []) if "missing" not in f.lower() and "unavailable" not in f.lower()]

    doc_order = [str(c.get("file_name") or "") for c in chunks]
    unique_docs = list(dict.fromkeys(doc_order))

    out: dict[str, Any] = {
        "doc_ranking": unique_docs[:10],
        "context_tokens_5": round(sum(est_tokens(c.get("text") or "") for c in chunks[:5]), 1),
        "context_tokens_10": round(sum(est_tokens(c.get("text") or "") for c in chunks[:10]), 1),
        "num_expanded_5": sum(1 for c in chunks[:5] if c.get("expanded_context")),
    }

    if not rel_set:
        return out

    for k in (3, 5, 10):
        top_docs = set(unique_docs[:k])
        hit = len(top_docs & rel_set)
        out[f"doc_precision_{k}"] = round(hit / k, 4)
        out[f"doc_recall_{k}"] = round(hit / len(rel_set), 4)
        # Passage/chunk-level evidence coverage using shared verbatim gold spans
        top_chunks = chunks[:k]
        if gold_spans:
            sp_hits = 0
            docs_with_span_hit = set()
            for sp in gold_spans:
                target_doc = sp["document_id"]
                target_span = norm(sp["span"])
                if any(
                    str(c.get("file_name") or "") == target_doc
                    and target_span in norm(str(c.get("text") or "") + " " + str(c.get("section_heading") or ""))
                    for c in top_chunks
                ):
                    sp_hits += 1
                    docs_with_span_hit.add(target_doc)
            out[f"span_cov_{k}"] = round(sp_hits / len(gold_spans), 4)
            if len(rel_set) > 1:
                out[f"multidoc_span_cov_{k}"] = round(len(docs_with_span_hit & rel_set) / len(rel_set), 4)
        if req_facts:
            joined = " ".join(
                norm(str(c.get("text") or "") + " " + str(c.get("section_heading") or ""))
                for c in top_chunks
            )
            f_hits = sum(1 for f in req_facts if norm(f) in joined)
            out[f"fact_recall_{k}"] = round(f_hits / len(req_facts), 4)

    out["doc_mrr"] = round(next((1.0 / i for i, d in enumerate(unique_docs, 1) if d in rel_set), 0.0), 4)
    out["doc_ndcg_5"] = round(ndcg_at_k(unique_docs, rel_set, 5), 4)
    out["doc_ndcg_10"] = round(ndcg_at_k(unique_docs, rel_set, 10), 4)

    # Relevant passage rate @5 (chunk contains at least one gold span OR exact fact from its relevant doc)
    rel_pass_5 = 0
    for c in chunks[:5]:
        fn = str(c.get("file_name") or "")
        txt = norm(str(c.get("text") or "") + " " + str(c.get("section_heading") or ""))
        if fn in rel_set and (
            any(sp["document_id"] == fn and norm(sp["span"]) in txt for sp in gold_spans)
            or any(norm(f) in txt for f in req_facts)
        ):
            rel_pass_5 += 1
    out["relevant_passage_rate_5"] = round(rel_pass_5 / min(5, max(1, len(chunks))), 4)
    return out


METRIC_KEYS = [
    "doc_precision_3", "doc_precision_5", "doc_precision_10",
    "doc_recall_3", "doc_recall_5", "doc_recall_10",
    "doc_mrr", "doc_ndcg_5", "doc_ndcg_10",
    "span_cov_3", "span_cov_5", "span_cov_10",
    "fact_recall_3", "fact_recall_5", "fact_recall_10",
    "multidoc_span_cov_5", "relevant_passage_rate_5",
    "context_tokens_5", "context_tokens_10",
]


def aggregate_rows(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    out: dict[str, Any] = {"experiment": label, "n_questions": len(rows)}
    ans_rows = [r for r in rows if r.get("relevant_document_ids")]
    out["n_with_gold_docs"] = len(ans_rows)
    for mk in METRIC_KEYS:
        vals = [r[mk] for r in rows if mk in r and r[mk] is not None]
        out[mk] = round(statistics.mean(vals), 4) if vals else None
    for tk in ("retrieval_ms", "rerank_ms", "select_ms", "expand_ms", "total_ms"):
        vals = [r["timings"][tk] for r in rows]
        out[f"median_{tk}"] = round(statistics.median(vals), 2) if vals else 0.0
        out[f"p95_{tk}"] = round(percentile(vals, 0.95), 2) if vals else 0.0
    out["mean_expanded_chunks_5"] = round(statistics.mean(r["num_expanded_5"] for r in rows), 3) if rows else 0.0
    return out


def bootstrap_ci(rows_a: dict[str, dict[str, Any]], rows_b: dict[str, dict[str, Any]], metric: str) -> dict[str, Any]:
    rng = random.Random(SEED)
    common = sorted(
        qid for qid in set(rows_a) & set(rows_b)
        if rows_a[qid].get(metric) is not None and rows_b[qid].get(metric) is not None
    )
    if not common:
        return {"n": 0, "diff_mean": None, "ci95_low": None, "ci95_high": None}
    diffs = [float(rows_b[qid][metric]) - float(rows_a[qid][metric]) for qid in common]
    mean_diff = statistics.mean(diffs)
    boots = []
    n = len(diffs)
    for _ in range(BOOTSTRAP_SAMPLES):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    return {
        "n": n,
        "diff_mean": round(mean_diff, 4),
        "ci95_low": round(percentile(boots, 0.025), 4),
        "ci95_high": round(percentile(boots, 0.975), 4),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run only 5 questions across experiments")
    parser.add_argument("--force-rebuild", action="store_true", help="Force rebuild FAISS indexes")
    parser.add_argument("--resume", action="store_true", help="Reuse completed experiment checkpoint files")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    IDX_DIR.mkdir(parents=True, exist_ok=True)

    dataset = json.loads((OUT / "dataset.json").read_text(encoding="utf-8"))
    six_questions = [q for q in dataset if q["corpus_condition"] == "six_papers"]
    if args.smoke:
        six_questions = six_questions[:5]
        print(f"SMOKE MODE: running {len(six_questions)} questions")

    six_records = load_records(OUT / "records_six_papers.jsonl")
    rev_records = load_records(OUT / "records_review.jsonl") if (OUT / "records_review.jsonl").exists() else []

    print("Loading embedding model:", MODEL_NAME, flush=True)
    model = _get_embedding_model(MODEL_NAME)

    # 1. Chunk & build indexes
    ext_timings = json.loads((OUT / "extraction_timings.json").read_text(encoding="utf-8")) if (OUT / "extraction_timings.json").exists() else {}
    build_rows = []
    if args.force_rebuild or not (IDX_DIR / "fixed_size.index").exists():
        print("Chunking fixed_size...", flush=True)
        t0 = time.perf_counter()
        c_fixed = fixed_size_chunk_records(six_records, chunk_size=180, overlap_words=30)
        build_rows.append(build_index_with_timing("fixed_size", c_fixed, time.perf_counter() - t0, model, force=args.force_rebuild))

    if args.force_rebuild or not (IDX_DIR / "semantic_structure.index").exists():
        print("Chunking semantic_structure...", flush=True)
        t0 = time.perf_counter()
        c_sem = SemanticStructureChunker(SemanticStructureConfig(), encoder=model).chunk_records(six_records)
        build_rows.append(build_index_with_timing("semantic_structure", c_sem, time.perf_counter() - t0, model, force=args.force_rebuild))

    if args.force_rebuild or not (IDX_DIR / "dynamic.index").exists():
        print("Chunking dynamic...", flush=True)
        t0 = time.perf_counter()
        c_dyn = DynamicChunker(ChunkingConfig()).chunk_records(six_records)
        build_rows.append(build_index_with_timing("dynamic", c_dyn, time.perf_counter() - t0, model, force=args.force_rebuild))

    if rev_records and (args.force_rebuild or not (IDX_DIR / "dynamic_plus_review.index").exists()):
        print("Chunking dynamic_plus_review...", flush=True)
        t0 = time.perf_counter()
        c_dyn_rev = DynamicChunker(ChunkingConfig()).chunk_records(six_records + rev_records)
        build_rows.append(build_index_with_timing("dynamic_plus_review", c_dyn_rev, time.perf_counter() - t0, model, force=args.force_rebuild))

    if build_rows:
        write_csv(OUT / "chunk_stats.csv", build_rows)
        eff_rows = [
            {
                "strategy": r["strategy"],
                "num_chunks": r["num_chunks"],
                "chunk_seconds": r["chunk_seconds"],
                "embed_seconds": r["embed_seconds"],
                "index_write_seconds": r["index_write_seconds"],
                "total_index_build_seconds": round(r["chunk_seconds"] + r["embed_seconds"] + r["index_write_seconds"], 4),
                "faiss_index_kb": round(r["faiss_index_bytes"] / 1024, 1),
                "metadata_json_kb": round(r["metadata_json_bytes"] / 1024, 1),
            }
            for r in build_rows
        ]
        write_csv(OUT / "efficiency_build.csv", eff_rows)
        print("Saved chunk_stats.csv and efficiency_build.csv", flush=True)

    # 2. Load cached retrievers & measure cold-start vs warm
    retrievers = {
        "fixed_size": CachedRetriever("fixed_size", model),
        "semantic_structure": CachedRetriever("semantic_structure", model),
        "dynamic": CachedRetriever("dynamic", model),
    }

    cold_start_ms: dict[str, float] = {}
    for rname, ret in retrievers.items():
        _, ct = ret.run(
            "What are the two RAG formulations?",
            hybrid=True, use_cross_encoder=True, query_aware=False, expand_context=False,
        )
        cold_start_ms[rname] = ct["total_ms"]
    print("Cold-start/warmup single-query ms:", cold_start_ms, flush=True)

    # 3. Run all 7 experiments (A-G)
    all_records: list[dict[str, Any]] = []
    by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for exp_id, strat_name, hybrid, use_ce, q_aware, expand in EXPERIMENTS:
        ckpt_file = OUT / f"{'smoke_' if args.smoke else ''}ckpt_{exp_id}.jsonl"
        cached_by_qid: dict[str, dict[str, Any]] = {}
        if args.resume and ckpt_file.exists():
            for l in ckpt_file.read_text(encoding="utf-8").splitlines():
                if not l.strip():
                    continue
                try:
                    obj = json.loads(l)
                    if obj.get("question_id"):
                        cached_by_qid[obj["question_id"]] = obj
                except json.JSONDecodeError:
                    continue
            if len(cached_by_qid) >= len(six_questions) and all(q["question_id"] in cached_by_qid for q in six_questions):
                loaded = [cached_by_qid[q["question_id"]] for q in six_questions]
                print(f"Skipping {exp_id} (loaded {len(loaded)} cached rows from {ckpt_file.name})", flush=True)
                all_records.extend(loaded)
                by_exp[exp_id] = loaded
                continue

        ret = retrievers[strat_name]
        t_exp = time.perf_counter()
        if cached_by_qid:
            print(f"Resuming {exp_id} ({len(cached_by_qid)}/{len(six_questions)} cached)...", flush=True)
        else:
            print(f"Running {exp_id} ({len(six_questions)} queries)...", flush=True)
        with ckpt_file.open("a" if (args.resume and cached_by_qid) else "w", encoding="utf-8") as cf:
            for q_idx, item in enumerate(six_questions, start=1):
                qid = item["question_id"]
                if qid in cached_by_qid:
                    row = cached_by_qid[qid]
                    all_records.append(row)
                    by_exp[exp_id].append(row)
                    continue
                chunks, timings = ret.run(
                    item["question_text"],
                    hybrid=hybrid,
                    use_cross_encoder=use_ce,
                    query_aware=q_aware,
                    expand_context=expand,
                    final_k=FINAL_K,
                )
                metrics = score_retrieval(item, chunks)
                row = {
                    "experiment": exp_id,
                    "strategy": strat_name,
                    "question_id": qid,
                    "split": item["split"],
                    "question_category": item["question_category"],
                    "answerability_label": item["answerability_label"],
                    "relevant_document_ids": item["relevant_document_ids"],
                    "timings": timings,
                    **metrics,
                    "top5_passages": [
                        {
                            "rank": i,
                            "file_name": c.get("file_name"),
                            "page_number": c.get("page_number"),
                            "section_heading": c.get("section_heading"),
                            "expanded_context": bool(c.get("expanded_context")),
                            "chunk_id": c.get("chunk_id"),
                            "text": c.get("text"),
                        }
                        for i, c in enumerate(chunks[:5], start=1)
                    ],
                }
                all_records.append(row)
                by_exp[exp_id].append(row)
                cf.write(json.dumps(row, ensure_ascii=False) + "\n")
                if q_idx % 20 == 0 or q_idx == len(six_questions):
                    cf.flush()
                    print(f"  {exp_id}: {q_idx}/{len(six_questions)} ({time.perf_counter() - t_exp:.1f}s)", flush=True)
        print(f"  Finished {exp_id} in {time.perf_counter() - t_exp:.1f}s", flush=True)

    prefix = "smoke_" if args.smoke else ""
    (OUT / f"{prefix}retrieval_per_question.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_records),
        encoding="utf-8",
    )

    agg_all = [aggregate_rows(by_exp[e[0]], e[0]) for e in EXPERIMENTS]
    agg_test = [aggregate_rows([r for r in by_exp[e[0]] if r["split"] == "test"], e[0]) for e in EXPERIMENTS]
    agg_dev = [aggregate_rows([r for r in by_exp[e[0]] if r["split"] == "dev"], e[0]) for e in EXPERIMENTS]
    write_csv(OUT / f"{prefix}retrieval_metrics_all.csv", agg_all)
    write_csv(OUT / f"{prefix}retrieval_metrics_test.csv", agg_test)
    write_csv(OUT / f"{prefix}retrieval_metrics_dev.csv", agg_dev)
    write_csv(OUT / f"{prefix}ablation_metrics.csv", agg_test if not args.smoke else agg_all)

    # Category breakdown on held-out test split for A, B, C, G
    cat_rows = []
    target_exps = ["A_fixed_shared", "B_semantic_shared", "C_dynamic_shared", "G_dynamic_full"]
    cats = sorted({q["question_category"] for q in six_questions if q["split"] == "test"})
    for cat in cats:
        for exp_id in target_exps:
            sub = [r for r in by_exp[exp_id] if r["split"] == "test" and r["question_category"] == cat]
            if not sub:
                continue
            ar = aggregate_rows(sub, exp_id)
            cat_rows.append({"category": cat, "experiment": exp_id, "n": ar["n_questions"], "doc_mrr": ar["doc_mrr"], "doc_recall_5": ar["doc_recall_5"], "span_cov_5": ar["span_cov_5"], "fact_recall_5": ar["fact_recall_5"], "context_tokens_5": ar["context_tokens_5"]})
    if cat_rows:
        write_csv(OUT / f"{prefix}retrieval_by_category_test.csv", cat_rows)

    # Paired bootstrap CIs on held-out test split (or all in smoke)
    scope = "test" if not args.smoke else "all"
    idx_by_exp = {
        exp_id: {r["question_id"]: r for r in rows if scope == "all" or r["split"] == scope}
        for exp_id, rows in by_exp.items()
    }
    pairs = [
        ("A_fixed_shared", "C_dynamic_shared"),
        ("B_semantic_shared", "C_dynamic_shared"),
        ("C_dynamic_shared", "F_dynamic_no_expand"),
        ("D_dynamic_no_rerank", "F_dynamic_no_expand"),
        ("E_dynamic_no_bm25", "F_dynamic_no_expand"),
        ("F_dynamic_no_expand", "G_dynamic_full"),
        ("A_fixed_shared", "G_dynamic_full"),
        ("B_semantic_shared", "G_dynamic_full"),
    ]
    ci_metrics = ["doc_mrr", "doc_recall_5", "doc_ndcg_10", "span_cov_5", "span_cov_10", "fact_recall_5", "context_tokens_5"]
    cis: dict[str, Any] = {"split": scope, "bootstrap_samples": BOOTSTRAP_SAMPLES, "seed": SEED, "pairs": {}}
    for a, b in pairs:
        cis["pairs"][f"{b}_minus_{a}"] = {
            m: bootstrap_ci(idx_by_exp[a], idx_by_exp[b], m) for m in ci_metrics
        }
    (OUT / f"{prefix}bootstrap_cis.json").write_text(json.dumps(cis, indent=2), encoding="utf-8")

    config = {
        "evaluation_version": "paper_eval_v1",
        "seed": SEED,
        "embedding_model": MODEL_NAME,
        "cross_encoder_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "candidate_k": CANDIDATE_K,
        "final_k": FINAL_K,
        "context_neighbors": CONTEXT_NEIGHBORS,
        "context_similarity_threshold": CONTEXT_SIM_THRESHOLD,
        "token_estimation": "whitespace_words * 1.33",
        "bm25_caching_note": "BM25Okapi tokenized corpus cached in memory per index (mathematically identical scores to rebuilding per query; removes repeated disk/tokenization overhead for clean warm timing).",
        "cold_start_first_query_ms": cold_start_ms,
        "extraction_timings": ext_timings,
        "chunker_configs": {
            "fixed_size": {"chunk_size": 180, "overlap_words": 30},
            "semantic_structure": {"target_words": 180, "min_words": 60, "max_words": 260, "similarity_threshold": 0.55},
            "dynamic": {
                "target_words": 180, "min_words": 60, "max_words": 260, "overlap_words": 30,
                "coherence_threshold": 0.08, "filter_noise_artifacts": True,
                "merge_section_intros": True, "split_large_tables": True, "include_context_prefix": True,
            },
        },
        "experiments": [
            {"id": e[0], "strategy": e[1], "hybrid": e[2], "cross_encoder": e[3], "query_aware_selection": e[4], "expand_context": e[5]}
            for e in EXPERIMENTS
        ],
    }
    (OUT / f"{prefix}config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("\n=== SUMMARY (TEST SPLIT) ===" if not args.smoke else "\n=== SMOKE SUMMARY ===")
    for row in (agg_test if not args.smoke else agg_all):
        print(
            f"{row['experiment']:22s} | MRR={row['doc_mrr']} R@3={row['doc_recall_3']} R@5={row['doc_recall_5']} "
            f"nDCG@10={row['doc_ndcg_10']} | Span@5={row['span_cov_5']} Fact@5={row['fact_recall_5']} "
            f"Tok@5={row['context_tokens_5']} | med={row['median_total_ms']}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
