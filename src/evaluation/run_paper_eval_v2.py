"""Paper Eval v2: Controlled comparison of v1 vs v2 architectural improvements.

Evaluates:
  1. Expansion ablation: no expansion vs legacy interleave vs improved anchor-attach
  2. Query-aware selection calibration: v2 select_passages() vs shared retrieval
  3. Fresh UNSEEN 30-question validation set (zero overlap with paper_eval_v1!)
     plus direct before/after comparison on paper_eval_v1 held-out test split.

Leaves data/evaluation/paper_eval_v1/ completely untouched!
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

from src.ingestion.vector_index import MODEL_NAME, _get_embedding_model
from src.retrieval.cross_encoder_reranker import rerank_with_cross_encoder
from src.retrieval.evidence_selection import is_document_level_query, question_facets, select_passages
from src.retrieval.retriever import _expand_context, _merge_candidates, _tokenize

V1_DIR = ROOT / "data" / "evaluation" / "paper_eval_v1"
IDX_DIR = V1_DIR / "indexes"
OUT = ROOT / "data" / "evaluation" / "paper_eval_v2"

P1 = "research paper1.pdf"
P2 = "research paper2.pdf"
P3 = "research paper3.pdf"
P4 = "research paper4.pdf"
P5 = "research paper5.pdf"
P6 = "research paper6.pdf"
ALL_SIX = [P1, P2, P3, P4, P5, P6]

CANDIDATE_K = 30
FINAL_K = 10
CONTEXT_NEIGHBORS = 1
CONTEXT_SIM_THRESHOLD = 0.35
MAX_EXPANSION_TOKENS = 220
SEED = 42
BOOTSTRAP_SAMPLES = 2000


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


def uq(
    qid: str,
    cat: str,
    text: str,
    relevant: list[str],
    answerability: str,
    ref: str,
    spans: list[tuple[str, str]],
    facts: list[str],
    behavior: str,
) -> dict[str, Any]:
    return {
        "question_id": qid,
        "split": "unseen_v2",
        "corpus_condition": "six_papers",
        "question_text": text,
        "selected_document_ids": ALL_SIX,
        "question_category": cat,
        "reference_answer": ref,
        "answerability_label": answerability,
        "relevant_document_ids": relevant,
        "gold_evidence_spans": [{"document_id": d, "span": s} for d, s in spans],
        "required_evidence_facts": facts,
        "expected_behavior": behavior,
        "annotation_status": "provisional_agent_authored_unseen_v2_requires_human_review",
    }


def build_unseen_v2_questions() -> list[dict[str, Any]]:
    """30 brand-new questions not present in paper_eval_v1."""
    return [
        # single_doc_factual (6)
        uq("U001", "single_doc_factual",
           "Which encoder architecture produces dense representations inside RAG's DPR retriever in paper 1?",
           [P1], "answerable", "BERT-base encoders are used for both query and document representations.",
           [(P1, "BERTBASE")], ["BERT"], "answer_grounded_with_citation"),
        uq("U002", "single_doc_factual",
           "What end-to-end open-domain QA accuracy does DPR achieve on Natural Questions compared to ORQA in paper 2?",
           [P2], "answerable", "DPR achieves 41.5% end-to-end QA accuracy vs 33.3% for ORQA on open Natural Questions.",
           [(P2, "41.5%")], ["41.5%", "33.3%", "ORQA"], "answer_grounded_with_citation"),
        uq("U003", "single_doc_factual",
           "Which closed-book parametric baseline is compared against RAG in paper 1's parameter discussion?",
           [P1], "answerable", "T5-11B is cited as the best-performing closed-book open-domain QA model.",
           [(P1, "T5-11B")], ["T5-11B"], "answer_grounded_with_citation"),
        uq("U004", "single_doc_factual",
           "What is the approximate context token count for 20 retrieved documents in paper 4?",
           [P4], "answerable", "20 total retrieved documents correspond to roughly 4K tokens.",
           [(P4, "4K tokens")], ["4K"], "answer_grounded_with_citation"),
        uq("U005", "single_doc_factual",
           "How does paper 5 justify choosing Wikipedia pages covering events since early 2022 for WikiEval?",
           [P5], "answerable", "Pages since early 2022 lie beyond the reported training cutoff of the evaluated model.",
           [(P5, "since the start of 2022")], ["2022", "training cutoff"], "answer_grounded_with_citation"),
        uq("U006", "single_doc_factual",
           "Which dataset is used in paper 6's inference-time critique-weight analysis?",
           [P6], "answerable", "Paper 6 analyzes critique-weight effects at inference time on ASQA.",
           [(P6, "ASQA")], ["ASQA"], "answer_grounded_with_citation"),

        # list_count (4)
        uq("U007", "list_count",
           "Name the three core quality aspects introduced in paper 5's Ragas evaluation framework.",
           [P5], "answerable", "Faithfulness, Answer Relevance, and Context Relevance.",
           [(P5, "Faithfulness"), (P5, "Answer Relevance"), (P5, "Context Relevance")],
           ["Faithfulness", "Answer Relevance", "Context Relevance"], "answer_grounded_with_citation"),
        uq("U008", "list_count",
           "List three developmental paradigms of RAG categorized in paper 3.",
           [P3], "answerable", "Naive RAG, Advanced RAG, and Modular RAG.",
           [(P3, "Naive RAG"), (P3, "Advanced RAG"), (P3, "Modular RAG")],
           ["Naive RAG", "Advanced RAG", "Modular RAG"], "answer_grounded_with_citation"),
        uq("U009", "list_count",
           "Name two settings used alongside multi-document QA to contextualize model performance in paper 4.",
           [P4], "answerable", "Closed-book setting and oracle setting.",
           [(P4, "closed-book"), (P4, "oracle")],
           ["closed-book", "oracle"], "answer_grounded_with_citation"),
        uq("U010", "list_count",
           "What are the three critique reflection tokens used by Self-RAG in paper 6?",
           [P6], "answerable", "ISREL, ISSUP, and ISUSE.",
           [(P6, "ISREL"), (P6, "ISSUP"), (P6, "ISUSE")],
           ["ISREL", "ISSUP", "ISUSE"], "answer_grounded_with_citation"),

        # explanation & methodology (5)
        uq("U011", "explanation",
           "What is the oracle setting described in paper 4's multi-document QA evaluation?",
           [P4], "answerable", "In the oracle setting, language models receive only the single document containing the answer.",
           [(P4, "single document that contains the answer")], ["oracle", "single document"], "answer_grounded_with_citation"),
        uq("U012", "explanation",
           "Why does paper 5 argue that measuring perplexity is insufficient to evaluate RAG systems?",
           [P5], "answerable", "Perplexity is not always predictive of downstream performance and requires inaccessible token probabilities for closed models like ChatGPT and GPT-4.",
           [(P5, "perplexity")], ["perplexity", "downstream"], "answer_grounded_with_citation"),
        uq("U013", "methodology",
           "What top-5 retrieval accuracy gain does DPR report over BM25 in paper 2's introduction?",
           [P2], "answerable", "DPR achieves 65.2% vs 42.9% in Top-5 accuracy compared to BM25.",
           [(P2, "65.2% vs. 42.9%")], ["65.2%", "42.9%"], "answer_grounded_with_citation"),
        uq("U014", "methodology",
           "How does paper 1 handle questions in MSMARCO that require access to gold passages?",
           [P1], "answerable", "Paper 1 treats MSMARCO as an open-domain abstractive QA task noting some questions cannot match reference answers without gold passages.",
           [(P1, "MSMARCO")], ["MSMARCO", "gold passages"], "answer_grounded_with_citation"),
        uq("U015", "methodology",
           "How does paper 6 allow users to control retrieval frequency for tasks demanding factual accuracy?",
           [P6], "answerable", "Self-RAG lets users set a retrieval threshold so the model retrieves passages more frequently when factual accuracy matters.",
           [(P6, "threshold")], ["threshold", "factual accuracy"], "answer_grounded_with_citation"),

        # multi_doc_comparison with explicit paper numbers (5)
        uq("U016", "multi_doc_comparison",
           "Compare how paper 1 and paper 5 address factual grounding in generated answers.",
           [P1, P5], "answerable", "Paper 1 grounds generation in retrieved Wikipedia passages via RAG, while paper 5 measures faithfulness by verifying generated statements against the retrieved context.",
           [(P1, "non-parametric"), (P5, "Faithfulness")], ["Wikipedia", "Faithfulness"], "compare_all_subjects_with_citations"),
        uq("U017", "multi_doc_comparison",
           "Compare the passage retrieval focus of paper 2 with the long-context evaluation focus of paper 4.",
           [P2, P4], "answerable", "Paper 2 focuses on improving dense passage retrieval accuracy over BM25, while paper 4 tests how well LLMs utilize relevant passages at different positions inside long contexts.",
           [(P2, "Lucene-BM25"), (P4, "position of relevant information")], ["Lucene-BM25", "position"], "compare_all_subjects_with_citations"),
        uq("U018", "multi_doc_comparison",
           "Compare the use of closed-book vs retrieval-augmented settings in paper 1 and paper 4.",
           [P1, P4], "answerable", "Paper 1 compares RAG against closed-book parametric baselines such as T5-11B, while paper 4 evaluates closed-book, oracle, and multi-document settings with distractors.",
           [(P1, "closed-book"), (P4, "closed-book")], ["closed-book", "oracle"], "compare_all_subjects_with_citations"),
        uq("U019", "multi_doc_comparison",
           "Compare how paper 3 and paper 5 discuss automated LLM-based evaluation.",
           [P3, P5], "answerable", "Paper 3 surveys RAG evaluation aspects, benchmarks, and tools including RAGAS, while paper 5 implements and validates Ragas prompts using gpt-3.5-turbo-16k on WikiEval.",
           [(P3, "Evaluation Aspects"), (P5, "gpt-3.5-turbo-16k")], ["Evaluation", "gpt-3.5-turbo-16k"], "compare_all_subjects_with_citations"),
        uq("U020", "multi_doc_comparison",
           "Compare the Adaptive Retrieval category in paper 3 with the threshold control mechanism in paper 6.",
           [P3, P6], "answerable", "Paper 3 defines adaptive retrieval as a high-level augmentation strategy, while paper 6 implements adaptive on-demand retrieval with configurable thresholds and reflection tokens.",
           [(P3, "Adaptive Retrieval"), (P6, "threshold")], ["Adaptive Retrieval", "threshold"], "compare_all_subjects_with_citations"),

        # multi_hop & multi_passage (4)
        uq("U021", "multi_hop",
           "How do paper 4's long-context findings motivate paper 5's Context Relevance metric?",
           [P4, P5], "answerable", "Paper 4 shows LLMs struggle to exploit relevant details placed in the middle of long contexts, which paper 5 directly cites to justify keeping retrieved contexts focused via Context Relevance.",
           [(P4, "middle"), (P5, "Context Relevance")], ["middle", "Context Relevance"], "combine_multi_doc_with_citations"),
        uq("U022", "multi_hop",
           "Which retrieval benchmark appears across paper 1 and paper 2 using a Wikipedia index?",
           [P1, P2], "answerable", "Both paper 1 and paper 2 evaluate on Natural Questions and TriviaQA over Wikipedia passages.",
           [(P1, "Natural Questions"), (P2, "Natural Questions")], ["Natural Questions"], "combine_multi_doc_with_citations"),
        uq("U023", "multi_passage",
           "In paper 5, explain both what WikiEval contains and how ChatGPT was used to create it.",
           [P5], "answerable", "WikiEval contains 50 Wikipedia pages from 2022 onward; ChatGPT suggested questions from the intro sections and generated answers from those contexts.",
           [(P5, "50 Wikipedia pages"), (P5, "asked ChatGPT to suggest a question")], ["50 Wikipedia pages", "ChatGPT"], "answer_grounded_with_citation"),
        uq("U024", "multi_passage",
           "In paper 3, summarize how the survey discusses both Naive RAG components and future multi-modal RAG.",
           [P3], "answerable", "Naive RAG consists of indexing, retrieval, and generation; Section VII discusses extending RAG beyond text to multi-modal RAG.",
           [(P3, "Naive RAG"), (P3, "Multi-modal RAG")], ["Naive RAG", "Multi-modal RAG"], "answer_grounded_with_citation"),

        # partially_answerable (2)
        uq("U025", "partially_answerable",
           "Compare paper 2's DPR retriever with Meta Llama 4 Maverick.",
           [P2], "partially_answerable", "Paper 2 describes DPR, while Llama 4 Maverick is not present in the uploaded documents.",
           [(P2, "dual-encoder")], ["DPR", "Llama 4 Maverick missing"], "partial_evidence_acknowledge_missing"),
        uq("U026", "partially_answerable",
           "What is the exact electricity usage in kWh to run Ragas in paper 5, and what OpenAI model does it call?",
           [P5], "partially_answerable", "Paper 5 uses gpt-3.5-turbo-16k, but does not report electricity consumption in kWh.",
           [(P5, "gpt-3.5-turbo-16k")], ["gpt-3.5-turbo-16k", "kWh unavailable"], "partial_evidence_acknowledge_missing"),

        # ambiguous (2)
        uq("U027", "ambiguous",
           "What is good in this?",
           [], "ambiguous", "Ambiguous referent and vague criterion; ask user to clarify.",
           [], [], "clarify_ambiguity"),
        uq("U028", "ambiguous",
           "Summarize that.",
           [], "ambiguous", "Ambiguous referent 'that' across six papers; ask user to clarify.",
           [], [], "clarify_ambiguity"),

        # unanswerable (2)
        uq("U029", "unanswerable",
           "What is the melting point of gold in Celsius?",
           [], "unanswerable", "Metallurgy facts are not present in the uploaded papers.",
           [], [], "insufficient_evidence"),
        uq("U030", "unanswerable",
           "Who won the Nobel Prize in Physics in 2025?",
           [], "unanswerable", "2025 Nobel Prize winners are not covered in the uploaded papers.",
           [], [], "insufficient_evidence"),
    ]


class CachedRetriever:
    def __init__(self, name: str, model: Any):
        self.name = name
        self.model = model
        self.index = faiss.read_index(str(IDX_DIR / f"{name}.index"))
        self.chunks: list[dict[str, Any]] = json.loads((IDX_DIR / f"{name}.json").read_text(encoding="utf-8"))
        tokenized = [
            _tokenize(str(c.get("context_text") or c.get("text") or "")) or ["__empty_document__"]
            for c in self.chunks
        ]
        self.bm25 = BM25Okapi(tokenized)

    def _dense(self, query: str, top_k: int) -> list[dict[str, Any]]:
        qv = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        qv = np.asarray(qv, dtype=np.float32)
        scores, idxs = self.index.search(qv, min(top_k, len(self.chunks)))
        out = []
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
        out = []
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
        query_aware: bool,
        expansion_mode: str,
        selective_expansion: bool = True,
        final_k: int = FINAL_K,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        t0 = time.perf_counter()
        dense = self._dense(question, CANDIDATE_K)
        lex = self._lexical(question, CANDIDATE_K)
        merged = _merge_candidates(dense, lex)
        ret_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        reranked = rerank_with_cross_encoder(query=question, candidates=merged)
        rr_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        if query_aware and reranked:
            facets = question_facets(question)
            doc_level = is_document_level_query(question)
            if len(facets) > 1:
                pools = []
                for f in facets:
                    fm = _merge_candidates(self._dense(f, CANDIDATE_K), self._lexical(f, CANDIDATE_K))
                    pools.append(rerank_with_cross_encoder(query=f, candidates=fm))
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
        sel_ms = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        if expansion_mode != "none" and selected:
            expanded_top5 = _expand_context(
                selected[:5],
                self.chunks,
                query=question,
                neighbors=CONTEXT_NEIGHBORS,
                same_section_only=True,
                similarity_threshold=CONTEXT_SIM_THRESHOLD,
                model_name=MODEL_NAME,
                expansion_mode=expansion_mode,
                max_expansion_tokens=MAX_EXPANSION_TOKENS,
                selective_expansion=selective_expansion,
            )
            if expansion_mode == "interleave":
                seen_ids = {str(c.get("chunk_id") or c.get("chunk_index")) for c in expanded_top5}
                final_chunks = expanded_top5 + [
                    c for c in selected[5:] if str(c.get("chunk_id") or c.get("chunk_index")) not in seen_ids
                ]
            else:
                final_chunks = expanded_top5 + selected[5:]
        else:
            final_chunks = [dict(c) for c in selected]
        exp_ms = (time.perf_counter() - t3) * 1000.0

        return final_chunks, {
            "retrieval_ms": round(ret_ms, 2),
            "rerank_ms": round(rr_ms, 2),
            "select_ms": round(sel_ms, 2),
            "expand_ms": round(exp_ms, 2),
            "total_ms": round(ret_ms + rr_ms + sel_ms + exp_ms, 2),
        }


def score_row(item: dict[str, Any], chunks: list[dict[str, Any]], anchor_ids_ref: list[str] | None = None) -> dict[str, Any]:
    rel_docs = list(item.get("relevant_document_ids") or [])
    rel_set = set(rel_docs)
    gold_spans = list(item.get("gold_evidence_spans") or [])
    req_facts = [f for f in (item.get("required_evidence_facts") or []) if "missing" not in f.lower() and "unavailable" not in f.lower()]

    unique_docs = list(dict.fromkeys(str(c.get("file_name") or "") for c in chunks))
    top5_ids = [str(c.get("chunk_id") or "") for c in chunks[:5]]
    displaced = 0
    if anchor_ids_ref is not None:
        displaced = len(set(anchor_ids_ref) - set(top5_ids))

    out: dict[str, Any] = {
        "context_tokens_5": round(sum(est_tokens(c.get("text") or "") for c in chunks[:5]), 1),
        "expanded_anchors_5": sum(1 for c in chunks[:5] if c.get("expanded_context")),
        "expanded_tokens_added_5": round(sum(float(c.get("expanded_tokens_added") or 0.0) for c in chunks[:5]), 1),
        "displaced_anchors_5": displaced,
    }
    if not rel_set:
        return out

    top3 = set(unique_docs[:3])
    top5 = set(unique_docs[:5])
    out["doc_recall_3"] = round(len(top3 & rel_set) / len(rel_set), 4)
    out["doc_recall_5"] = round(len(top5 & rel_set) / len(rel_set), 4)
    out["doc_mrr"] = round(next((1.0 / i for i, d in enumerate(unique_docs, 1) if d in rel_set), 0.0), 4)
    rels = [1 if d in rel_set else 0 for d in unique_docs[:10]]
    ideal = [1] * min(len(rel_set), 10)
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels) if r > 0)
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal) if r > 0)
    out["doc_ndcg_10"] = round(dcg / idcg, 4) if idcg > 0 else 0.0

    for k in (5, 10):
        tc = chunks[:k]
        if gold_spans:
            hits = sum(
                1 for sp in gold_spans
                if any(
                    str(c.get("file_name") or "") == sp["document_id"]
                    and norm(sp["span"]) in norm(str(c.get("text") or "") + " " + str(c.get("section_heading") or ""))
                    for c in tc
                )
            )
            out[f"span_cov_{k}"] = round(hits / len(gold_spans), 4)
        if req_facts:
            joined = " ".join(norm(str(c.get("text") or "") + " " + str(c.get("section_heading") or "")) for c in tc)
            out[f"fact_recall_{k}"] = round(sum(1 for f in req_facts if norm(f) in joined) / len(req_facts), 4)
    return out


def aggregate(rows: list[dict[str, Any]], label: str, dataset_name: str) -> dict[str, Any]:
    keys = [
        "doc_mrr", "doc_recall_3", "doc_recall_5", "doc_ndcg_10",
        "span_cov_5", "span_cov_10", "fact_recall_5", "fact_recall_10",
        "context_tokens_5", "expanded_anchors_5", "expanded_tokens_added_5", "displaced_anchors_5",
    ]
    res: dict[str, Any] = {"dataset": dataset_name, "experiment": label, "n_questions": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows if k in r and r[k] is not None]
        res[k] = round(statistics.mean(vals), 4) if vals else None
    res["queries_displaced_5"] = sum(1 for r in rows if (r.get("displaced_anchors_5") or 0) > 0)
    res["queries_expanded_5"] = sum(1 for r in rows if (r.get("expanded_anchors_5") or 0) > 0)
    res["median_total_ms"] = round(statistics.median(r["timings"]["total_ms"] for r in rows), 1)
    res["median_expand_ms"] = round(statistics.median(r["timings"]["expand_ms"] for r in rows), 1)
    return res


def bootstrap_diff(ra: dict[str, dict[str, Any]], rb: dict[str, dict[str, Any]], metric: str) -> dict[str, Any]:
    rng = random.Random(SEED)
    common = sorted(q for q in set(ra) & set(rb) if ra[q].get(metric) is not None and rb[q].get(metric) is not None)
    if not common:
        return {"n": 0, "diff_mean": None, "ci95_low": None, "ci95_high": None}
    diffs = [float(rb[q][metric]) - float(ra[q][metric]) for q in common]
    n = len(diffs)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOTSTRAP_SAMPLES))
    return {"n": n, "diff_mean": round(statistics.mean(diffs), 4), "ci95_low": round(percentile(boots, 0.025), 4), "ci95_high": round(percentile(boots, 0.975), 4)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unseen-only", action="store_true", help="Run only the 30-question unseen_v2 set")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Verify verbatim gold spans for unseen_v2
    six_records = [json.loads(l) for l in (V1_DIR / "records_six_papers.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    doc_text: dict[str, str] = {}
    for rec in six_records:
        fn = rec.get("file_name", "")
        doc_text[fn] = doc_text.get(fn, "") + " " + norm(str(rec.get("text") or "")) + " " + norm(str(rec.get("section_heading") or ""))

    unseen_qs = build_unseen_v2_questions()
    bad = []
    for item in unseen_qs:
        for sp in item["gold_evidence_spans"]:
            if norm(sp["span"]) not in doc_text.get(sp["document_id"], ""):
                bad.append((item["question_id"], sp["document_id"], sp["span"]))
    if bad:
        print("UNSEEN SPAN FAILURES:", bad)
        return 1
    (OUT / "unseen_v2_dataset.json").write_text(json.dumps(unseen_qs, indent=2), encoding="utf-8")
    print(f"Verified all {sum(len(q['gold_evidence_spans']) for q in unseen_qs)} gold spans across {len(unseen_qs)} unseen_v2 questions!", flush=True)

    # 2. Load models & retrievers (reusing exact v1 indexes for clean controlled comparison!)
    model = _get_embedding_model(MODEL_NAME)
    ret_dyn = CachedRetriever("dynamic", model)
    ret_fix = CachedRetriever("fixed_size", model)

    configs = [
        ("A_fixed_shared", ret_fix, False, "none", False),
        ("C_dynamic_shared", ret_dyn, False, "none", False),
        ("F_v2_no_expand", ret_dyn, True, "none", False),
        ("G_legacy_interleave", ret_dyn, True, "interleave", False),
        ("G_v2_attach", ret_dyn, True, "attach", True),
    ]

    datasets: list[tuple[str, list[dict[str, Any]]]] = [("unseen_v2", unseen_qs)]
    if not args.unseen_only:
        v1_all = json.loads((V1_DIR / "dataset.json").read_text(encoding="utf-8"))
        v1_test = [q for q in v1_all if q["corpus_condition"] == "six_papers" and q["split"] == "test"]
        datasets.append(("v1_test_regression", v1_test))

    summary_rows: list[dict[str, Any]] = []
    all_out: list[dict[str, Any]] = []
    ci_out: dict[str, Any] = {}

    for ds_name, qs in datasets:
        print(f"\n=== Running {ds_name} ({len(qs)} questions) ===", flush=True)
        by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        anchor_refs: dict[str, list[str]] = {}
        # Warmup once
        ret_dyn.run(qs[0]["question_text"], query_aware=True, expansion_mode="none")

        for exp_id, ret, qa, emode, sel_only in configs:
            t0 = time.perf_counter()
            for idx, item in enumerate(qs, start=1):
                qid = item["question_id"]
                chunks, timings = ret.run(
                    item["question_text"],
                    query_aware=qa,
                    expansion_mode=emode,
                    selective_expansion=sel_only,
                    final_k=FINAL_K,
                )
                if exp_id == "F_v2_no_expand":
                    anchor_refs[qid] = [str(c.get("chunk_id") or "") for c in chunks[:5]]
                ref_ids = anchor_refs.get(qid) if exp_id in ("G_legacy_interleave", "G_v2_attach") else None
                metrics = score_row(item, chunks, anchor_ids_ref=ref_ids)
                row = {
                    "dataset": ds_name,
                    "experiment": exp_id,
                    "question_id": qid,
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
                            "page_numbers": c.get("page_numbers"),
                            "section_heading": c.get("section_heading"),
                            "chunk_id": c.get("chunk_id"),
                            "expanded_context": bool(c.get("expanded_context")),
                            "expanded_tokens_added": float(c.get("expanded_tokens_added") or 0.0),
                            "text": c.get("text"),
                        }
                        for i, c in enumerate(chunks[:5], start=1)
                    ],
                }
                by_exp[exp_id].append(row)
                all_out.append(row)
                if idx % 30 == 0 or idx == len(qs):
                    print(f"  {ds_name} | {exp_id}: {idx}/{len(qs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
            s = aggregate(by_exp[exp_id], exp_id, ds_name)
            summary_rows.append(s)
            print(
                f"  -> {exp_id:20s} MRR={s['doc_mrr']} R@5={s['doc_recall_5']} nDCG@10={s['doc_ndcg_10']} "
                f"Span@5={s['span_cov_5']} Fact@5={s['fact_recall_5']} Tok@5={s['context_tokens_5']} "
                f"displ={s['queries_displaced_5']}/{len(qs)} exp={s['queries_expanded_5']}/{len(qs)} med={s['median_total_ms']}ms",
                flush=True,
            )

        idx_map = {e: {r["question_id"]: r for r in rows} for e, rows in by_exp.items()}
        ci_out[ds_name] = {
            f"{b}_minus_{a}": {
                m: bootstrap_diff(idx_map[a], idx_map[b], m)
                for m in ("doc_mrr", "doc_recall_5", "span_cov_5", "fact_recall_5", "context_tokens_5")
            }
            for a, b in [
                ("F_v2_no_expand", "G_legacy_interleave"),
                ("F_v2_no_expand", "G_v2_attach"),
                ("G_legacy_interleave", "G_v2_attach"),
                ("C_dynamic_shared", "F_v2_no_expand"),
                ("A_fixed_shared", "G_v2_attach"),
            ]
        }

    (OUT / "retrieval_v2_per_question.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_out),
        encoding="utf-8",
    )
    with (OUT / "retrieval_v2_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    (OUT / "bootstrap_cis_v2.json").write_text(json.dumps(ci_out, indent=2), encoding="utf-8")
    print("\nSaved paper_eval_v2 retrieval outputs!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
