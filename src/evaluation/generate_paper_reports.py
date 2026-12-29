"""Generate pure-Python SVG plots and research-ready Markdown reports.

Reads ONLY real measured files under data/evaluation/paper_eval_v1/.
Never fabricates or hardcodes experimental scores.
"""

from __future__ import annotations

import csv
import html
import json
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "evaluation" / "paper_eval_v1"
PLOTS = OUT / "plots"

COLORS = [
    "#2e7d32",  # green (proposed / primary)
    "#1565c0",  # blue
    "#ef6c00",  # orange
    "#6a1b9a",  # purple
    "#c62828",  # red
    "#00838f",  # teal
    "#455a64",  # slate
]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fnum(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        return float(val)
    except (ValueError, TypeError):
        return default


def fmt(val: Any, digits: int = 3) -> str:
    if val is None or val == "":
        return "—"
    try:
        return f"{float(val):.{digits}f}"
    except (ValueError, TypeError):
        return str(val)


def grouped_bar_svg(
    title: str,
    categories: list[str],
    series: list[tuple[str, list[float], str]],
    y_max: float = 1.0,
    y_label: str = "Score",
    width: int = 860,
    height: int = 390,
) -> str:
    left, right, top, bottom = 68, 30, 62, 76
    pw = width - left - right
    ph = height - top - bottom
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width/2}" y="26" text-anchor="middle" font-size="16" font-weight="600" fill="#1b2620">{html.escape(title)}</text>',
    ]
    # Grid lines
    ticks = 5
    for i in range(ticks + 1):
        val = y_max * i / ticks
        y = top + ph - (val / y_max) * ph
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+pw}" y2="{y:.1f}" stroke="#e2e8e4" stroke-width="1"/>')
        lbl = f"{val:.2f}" if y_max <= 1.2 else f"{val:.0f}"
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#4a5550">{lbl}</text>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}" stroke="#6b7a72" stroke-width="1.2"/>')
    parts.append(f'<line x1="{left}" y1="{top+ph}" x2="{left+pw}" y2="{top+ph}" stroke="#6b7a72" stroke-width="1.2"/>')
    parts.append(f'<text x="18" y="{top+ph/2}" text-anchor="middle" font-size="12" fill="#334039" transform="rotate(-90 18 {top+ph/2})">{html.escape(y_label)}</text>')

    n_cat = max(1, len(categories))
    n_ser = max(1, len(series))
    group_w = pw / n_cat
    inner_w = group_w * 0.78
    bar_w = inner_w / n_ser

    for ci, cat in enumerate(categories):
        gx = left + ci * group_w + (group_w - inner_w) / 2
        for si, (sname, vals, color) in enumerate(series):
            v = vals[ci] if ci < len(vals) else 0.0
            bh = max(0.0, min(v, y_max) / y_max * ph)
            bx = gx + si * bar_w
            by = top + ph - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(4, bar_w-2):.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
            val_txt = f"{v:.2f}" if y_max <= 1.2 else f"{v:.0f}"
            parts.append(f'<text x="{bx + (bar_w-2)/2:.1f}" y="{max(top+10, by-4):.1f}" text-anchor="middle" font-size="9" fill="#2c3a32">{val_txt}</text>')
        parts.append(f'<text x="{left + (ci + 0.5)*group_w:.1f}" y="{top+ph+20}" text-anchor="middle" font-size="11" fill="#1b2620">{html.escape(cat)}</text>')

    # Legend
    lx = left
    ly = height - 24
    for sname, _, color in series:
        parts.append(f'<rect x="{lx}" y="{ly-10}" width="12" height="12" fill="{color}" rx="2"/>')
        parts.append(f'<text x="{lx+17}" y="{ly}" font-size="11" fill="#2c3a32">{html.escape(sname)}</text>')
        lx += max(120, len(sname) * 7 + 34)

    parts.append("</svg>")
    return "\n".join(parts)


def stacked_latency_svg(rows: list[dict[str, str]], width: int = 860, height: int = 380) -> str:
    left, right, top, bottom = 70, 30, 62, 100
    pw = width - left - right
    ph = height - top - bottom
    stages = [
        ("median_retrieval_ms", "Dense+BM25 Retrieval", "#1565c0"),
        ("median_rerank_ms", "Reranking", "#ef6c00"),
        ("median_select_ms", "Query-Aware Selection", "#6a1b9a"),
        ("median_expand_ms", "Context Expansion", "#2e7d32"),
    ]
    totals = [sum(fnum(r.get(k)) for k, _, _ in stages) for r in rows]
    y_max = max(100.0, max(totals, default=100.0) * 1.18)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width/2}" y="26" text-anchor="middle" font-size="16" font-weight="600" fill="#1b2620">Median Warm Stage Latency by Experiment (ms)</text>',
    ]
    for i in range(6):
        val = y_max * i / 5
        y = top + ph - (val / y_max) * ph
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+pw}" y2="{y:.1f}" stroke="#e2e8e4"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#4a5550">{val:.0f}</text>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}" stroke="#6b7a72"/>')
    parts.append(f'<line x1="{left}" y1="{top+ph}" x2="{left+pw}" y2="{top+ph}" stroke="#6b7a72"/>')
    parts.append(f'<text x="18" y="{top+ph/2}" text-anchor="middle" font-size="12" fill="#334039" transform="rotate(-90 18 {top+ph/2})">Milliseconds</text>')

    n = max(1, len(rows))
    gw = pw / n
    bw = gw * 0.56
    for i, r in enumerate(rows):
        bx = left + i * gw + (gw - bw) / 2
        cur_y = top + ph
        total = 0.0
        for key, _, color in stages:
            v = fnum(r.get(key))
            bh = v / y_max * ph
            if bh > 0.2:
                parts.append(f'<rect x="{bx:.1f}" y="{cur_y-bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}"/>')
                cur_y -= bh
            total += v
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{max(top+10, cur_y-4):.1f}" text-anchor="middle" font-size="10" fill="#1b2620">{total:.0f} ms</text>')
        lbl = r.get("experiment", "").replace("_", " ")
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{top+ph+18}" text-anchor="middle" font-size="10" fill="#1b2620" transform="rotate(18 {bx+bw/2:.1f} {top+ph+18})">{html.escape(lbl)}</text>')

    lx, ly = left, height - 20
    for _, name, color in stages:
        parts.append(f'<rect x="{lx}" y="{ly-10}" width="12" height="12" fill="{color}" rx="2"/>')
        parts.append(f'<text x="{lx+17}" y="{ly}" font-size="11" fill="#2c3a32">{html.escape(name)}</text>')
        lx += max(150, len(name) * 6.8 + 30)
    parts.append("</svg>")
    return "\n".join(parts)


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def winner_row(metric: str, items: list[tuple[str, float | None]], higher_is_better: bool = True) -> list[str]:
    valid = [(n, v) for n, v in items if v is not None]
    if not valid:
        return [metric, "—", "—"]
    best_n, best_v = (max if higher_is_better else min)(valid, key=lambda x: x[1])
    return [metric, best_n, f"{best_v:.4f}"]


def main() -> int:
    PLOTS.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((OUT / "dataset_manifest.json").read_text(encoding="utf-8"))
    config = json.loads((OUT / "config.json").read_text(encoding="utf-8")) if (OUT / "config.json").exists() else {}
    chunk_stats = read_csv(OUT / "chunk_stats.csv")
    eff_build = read_csv(OUT / "efficiency_build.csv")
    ret_test = read_csv(OUT / "retrieval_metrics_test.csv")
    ret_dev = read_csv(OUT / "retrieval_metrics_dev.csv")
    ret_all = read_csv(OUT / "retrieval_metrics_all.csv")
    cat_test = read_csv(OUT / "retrieval_by_category_test.csv")
    cis = json.loads((OUT / "bootstrap_cis.json").read_text(encoding="utf-8")) if (OUT / "bootstrap_cis.json").exists() else {}
    exp_audit = json.loads((OUT / "expansion_audit.json").read_text(encoding="utf-8")) if (OUT / "expansion_audit.json").exists() else {}
    ans_sum = read_csv(OUT / "answer_metrics_summary.csv")
    ans_rows = [
        json.loads(l)
        for l in (OUT / "answer_eval_per_question.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ] if (OUT / "answer_eval_per_question.jsonl").exists() else []
    ret_rows = [
        json.loads(l)
        for l in (OUT / "retrieval_per_question.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ] if (OUT / "retrieval_per_question.jsonl").exists() else []

    by_exp = {r["experiment"]: r for r in ret_test}

    # --- SVG PLOTS ---
    if all(e in by_exp for e in ("A_fixed_shared", "B_semantic_shared", "C_dynamic_shared", "G_dynamic_full")):
        cats = ["MRR", "Recall@3", "Recall@5", "nDCG@10", "Span@5", "Fact@5"]
        keys = ["doc_mrr", "doc_recall_3", "doc_recall_5", "doc_ndcg_10", "span_cov_5", "fact_recall_5"]
        series = [
            ("A: Fixed-size", [fnum(by_exp["A_fixed_shared"][k]) for k in keys], "#1565c0"),
            ("B: Semantic/Struct", [fnum(by_exp["B_semantic_shared"][k]) for k in keys], "#ef6c00"),
            ("C: Dynamic (shared)", [fnum(by_exp["C_dynamic_shared"][k]) for k in keys], "#66bb6a"),
            ("G: Dynamic (full)", [fnum(by_exp["G_dynamic_full"][k]) for k in keys], "#1b5e20"),
        ]
        (PLOTS / "retrieval_comparison_test.svg").write_text(
            grouped_bar_svg("Retrieval & Evidence Coverage (Held-out Test Split)", cats, series, y_max=1.0, y_label="Score"),
            encoding="utf-8",
        )

    if chunk_stats:
        six_cs = [r for r in chunk_stats if r["strategy"] in ("fixed_size", "semantic_structure", "dynamic")]
        if six_cs:
            c_names = [r["strategy"] for r in six_cs]
            c_series = [
                ("Total Chunks", [fnum(r["num_chunks"]) for r in six_cs], "#1565c0"),
                ("<40w Chunks", [fnum(r["chunks_lt_40w"]) for r in six_cs], "#ef6c00"),
                ("Mean Words", [fnum(r["mean_words"]) for r in six_cs], "#2e7d32"),
                ("Max Words", [fnum(r["max_words"]) for r in six_cs], "#c62828"),
            ]
            y_m = max(100.0, max(max(vals) for _, vals, _ in c_series) * 1.15)
            (PLOTS / "chunk_size_distributions.svg").write_text(
                grouped_bar_svg("Chunk Count and Size Characteristics (Six-Paper Corpus)", c_names, c_series, y_max=y_m, y_label="Count / Words"),
                encoding="utf-8",
            )

    if ret_test:
        ab_exps = ["C_dynamic_shared", "D_dynamic_no_rerank", "E_dynamic_no_bm25", "F_dynamic_no_expand", "G_dynamic_full"]
        ab_rows = [by_exp[e] for e in ab_exps if e in by_exp]
        if ab_rows:
            cats = [r["experiment"].replace("_dynamic_", " ").replace("_", " ") for r in ab_rows]
            series = [
                ("Doc MRR", [fnum(r["doc_mrr"]) for r in ab_rows], "#1565c0"),
                ("Span Cov@5", [fnum(r["span_cov_5"]) for r in ab_rows], "#2e7d32"),
                ("Fact Recall@5", [fnum(r["fact_recall_5"]) for r in ab_rows], "#ef6c00"),
            ]
            (PLOTS / "ablation_comparison.svg").write_text(
                grouped_bar_svg("Ablation Study on Held-out Test Split (C–G)", cats, series, y_max=1.0, y_label="Score"),
                encoding="utf-8",
            )
        (PLOTS / "latency_breakdown.svg").write_text(stacked_latency_svg(ret_test), encoding="utf-8")

    if ans_sum:
        cats = ["Correctness", "Relevance", "Faithfulness", "Behavior OK", "Abstention OK", "False Ver. (↓)"]
        keys = [
            "judge_correctness_all", "judge_relevance_all", "judge_faithfulness_all",
            "judge_behavior_ok_rate", "correct_abstention_rate", "false_verified_rate",
        ]
        a_colors = {"A_fixed_shared": "#1565c0", "B_semantic_shared": "#ef6c00", "G_dynamic_full": "#1b5e20"}
        series = [
            (r["experiment"], [fnum(r.get(k)) for k in keys], a_colors.get(r["experiment"], "#455a64"))
            for r in ans_sum
        ]
        (PLOTS / "answer_quality_comparison.svg").write_text(
            grouped_bar_svg("Answer Quality & Independent Judge Metrics (llama3.1:8b Judge)", cats, series, y_max=1.0, y_label="Rate / Score"),
            encoding="utf-8",
        )

    # --- FAILURE ANALYSIS ---
    fail_lines = [
        "# Failure-Case Analysis (`paper_eval_v1`)",
        "",
        "Automatically extracted from measured retrieval and answer-evaluation artifacts.",
        "",
    ]
    if ret_rows:
        test_ret: dict[str, dict[str, dict[str, Any]]] = {}
        for r in ret_rows:
            if r["split"] == "test" and r["experiment"] in ("A_fixed_shared", "C_dynamic_shared", "G_dynamic_full"):
                test_ret.setdefault(r["question_id"], {})[r["experiment"]] = r
        dyn_worse = []
        dyn_better = []
        for qid, grp in sorted(test_ret.items()):
            a, g = grp.get("A_fixed_shared"), grp.get("G_dynamic_full")
            if not a or not g or a.get("doc_mrr") is None or g.get("doc_mrr") is None:
                continue
            dm = float(g["doc_mrr"]) - float(a["doc_mrr"])
            ds = float(g.get("span_cov_5") or 0) - float(a.get("span_cov_5") or 0)
            if dm < -0.1 or ds < -0.2:
                dyn_worse.append((dm, ds, qid, a, g))
            elif dm > 0.1 or ds > 0.2:
                dyn_better.append((dm, ds, qid, a, g))
        dyn_worse.sort()
        dyn_better.sort(reverse=True)
        fail_lines += [f"## 1. Retrieval Cases Where Proposed `G_dynamic_full` Trailed `A_fixed_shared` ({len(dyn_worse)} cases)", ""]
        for dm, ds, qid, a, g in dyn_worse[:8]:
            fail_lines.append(
                f"- **{qid}** (`{a['question_category']}`): Gold={a['relevant_document_ids']} | "
                f"MRR A={a['doc_mrr']} vs G={g['doc_mrr']} (Δ={dm:+.3f}) | "
                f"Span@5 A={a.get('span_cov_5')} vs G={g.get('span_cov_5')} (Δ={ds:+.3f}) | "
                f"Top docs G={g['doc_ranking'][:4]}"
            )
        fail_lines += ["", f"## 2. Retrieval Cases Where Proposed `G_dynamic_full` Beat `A_fixed_shared` ({len(dyn_better)} cases)", ""]
        for dm, ds, qid, a, g in dyn_better[:8]:
            fail_lines.append(
                f"- **{qid}** (`{a['question_category']}`): Gold={a['relevant_document_ids']} | "
                f"MRR A={a['doc_mrr']} vs G={g['doc_mrr']} (Δ={dm:+.3f}) | "
                f"Span@5 A={a.get('span_cov_5')} vs G={g.get('span_cov_5')} (Δ={ds:+.3f}) | "
                f"Top docs A={a['doc_ranking'][:4]} vs G={g['doc_ranking'][:4]}"
            )
    if ans_rows:
        fv_cases = [
            r for r in ans_rows
            if str(r.get("verification_status") or "").lower() == "verified"
            and (
                r["answerability_label"] in ("unanswerable", "ambiguous")
                or ((r.get("judge") or {}).get("faithfulness") is not None and float(r["judge"]["faithfulness"]) < 0.7)
                or ((r.get("judge") or {}).get("answer_relevance") is not None and float(r["judge"]["answer_relevance"]) < 0.6)
            )
        ]
        fail_lines += ["", f"## 3. False Verified Cases (Generator Badge=`Verified`, Independent Judge Flagged) ({len(fv_cases)} cases)", ""]
        for r in fv_cases[:15]:
            j = r.get("judge") or {}
            fail_lines.append(
                f"- **{r['question_id']}** | `{r['experiment']}` | `{r['question_category']}` | "
                f"faith={j.get('faithfulness')} rel={j.get('answer_relevance')} corr={j.get('answer_correctness')} | "
                f"_{j.get('rationale', '')}_"
            )
    (OUT / "failure_analysis.md").write_text("\n".join(fail_lines) + "\n", encoding="utf-8")

    # --- REPRODUCE.MD ---
    repro = [
        "# Reproduction Instructions (`paper_eval_v1`)",
        "",
        "## Environment & Models",
        "- Python venv: `.venv/Scripts/python.exe` (Windows)",
        f"- Embedding model: `{config.get('embedding_model', 'sentence-transformers/all-MiniLM-L6-v2')}`",
        f"- Cross-encoder reranker: `{config.get('cross_encoder_model', 'cross-encoder/ms-marco-MiniLM-L-6-v2')}`",
        "- Generator & internal verifier (Ollama): `llama3.2:3b`",
        "- Independent external judge (Ollama): `llama3.1:8b`",
        f"- Random seed: `{config.get('seed', 42)}` | Bootstrap resamples: `2000`",
        "- Token estimation: `whitespace_words * 1.33` (tiktoken not installed)",
        "",
        "## Exact Commands",
        "```powershell",
        "# 1. Run unit tests",
        ".venv\\Scripts\\python.exe -m pytest tests/test_dynamic_chunker.py -v",
        "",
        "# 2. Rebuild and verify all 170 questions & 235 verbatim gold spans",
        ".venv\\Scripts\\python.exe src/evaluation/build_paper_eval_dataset.py",
        "",
        "# 3. Build indexes & run full 150 x 7 retrieval/ablation/efficiency evaluation",
        ".venv\\Scripts\\python.exe src/evaluation/run_paper_eval.py --force-rebuild",
        "",
        "# 4. Run live Ollama answer generation (llama3.2:3b) + independent judge (llama3.1:8b)",
        ".venv\\Scripts\\python.exe src/evaluation/run_paper_answer_eval.py",
        "",
        "# 5. Regenerate SVG plots & Markdown reports",
        ".venv\\Scripts\\python.exe src/evaluation/generate_paper_reports.py",
        "```",
        "",
        "Historical directories `data/evaluation/fresh_pilot_six_papers/` and `data/evaluation/results/` are untouched.",
    ]
    (OUT / "REPRODUCE.md").write_text("\n".join(repro) + "\n", encoding="utf-8")

    # --- REPORT.MD ---
    rep = [
        "# Research Evaluation Report: Context-Aware RAG with Dynamic Document Chunking (`paper_eval_v1`)",
        "",
        f"> **Annotation Notice:** All `{manifest['total_questions']}` questions (`{manifest['six_papers_count']}` six-paper + `{manifest['six_papers_plus_review_count']}` review-condition) carry `provisional_agent_authored_requires_human_review`. All `{manifest['total_gold_spans_checked']}` gold evidence spans were verified verbatim inside the extracted records.",
        "",
        "## 1. Corpus & Chunking Statistics",
        "",
    ]
    if chunk_stats:
        rep.append(md_table(
            ["Strategy", "Chunks", "Mean w", "Median w", "P95 w", "Min/Max w", "≤1w", "<40w", ">300w", "Tables", "Index KB"],
            [[
                r["strategy"], r["num_chunks"], r["mean_words"], r["median_words"], r["p95_words"],
                f"{r['min_words']}/{r['max_words']}", r["chunks_le_1w"], r["chunks_lt_40w"],
                r["chunks_gt_300w"], r["table_chunks"], f"{fnum(r['faiss_index_bytes'])/1024:.1f}"
            ] for r in chunk_stats],
        ))
        rep.append("")
    if eff_build:
        rep.append("### Index Build Time Breakdown")
        rep.append(md_table(
            ["Strategy", "Chunk (s)", "Embed (s)", "Write (s)", "Total Build (s)", "Metadata KB"],
            [[r["strategy"], r["chunk_seconds"], r["embed_seconds"], r["index_write_seconds"], r["total_index_build_seconds"], r["metadata_json_kb"]] for r in eff_build],
        ))
        rep.append("")

    rep += ["## 2. Retrieval & Ablation Metrics (Held-out Test Split, n=120)", ""]
    if ret_test:
        rep.append(md_table(
            ["Experiment", "P@3", "R@3", "R@5", "R@10", "MRR", "nDCG@5", "nDCG@10", "Span@3", "Span@5", "Span@10", "Fact@5", "MD-Cov@5", "Tok@5", "Med ms", "P95 ms"],
            [[
                r["experiment"], fmt(r["doc_precision_3"]), fmt(r["doc_recall_3"]), fmt(r["doc_recall_5"]),
                fmt(r["doc_recall_10"]), fmt(r["doc_mrr"]), fmt(r["doc_ndcg_5"]), fmt(r["doc_ndcg_10"]),
                fmt(r["span_cov_3"]), fmt(r["span_cov_5"]), fmt(r["span_cov_10"]), fmt(r["fact_recall_5"]),
                fmt(r["multidoc_span_cov_5"]), fmt(r["context_tokens_5"], 0),
                fmt(r["median_total_ms"], 1), fmt(r["p95_total_ms"], 1),
            ] for r in ret_test],
        ))
        rep.append("")

    rep += ["## 3. Paired 95% Bootstrap Confidence Intervals (Test Split, 2,000 resamples)", ""]
    if cis.get("pairs"):
        ci_rows = []
        for pair_name, metrics_map in cis["pairs"].items():
            row = [pair_name]
            for mk in ("doc_mrr", "doc_recall_5", "doc_ndcg_10", "span_cov_5", "fact_recall_5"):
                d = metrics_map.get(mk) or {}
                if d.get("diff_mean") is not None:
                    row.append(f"{d['diff_mean']:+.3f} [{d['ci95_low']:+.3f}, {d['ci95_high']:+.3f}]")
                else:
                    row.append("—")
            ci_rows.append(row)
        rep.append(md_table(["Comparison (B − A)", "Δ MRR", "Δ R@5", "Δ nDCG@10", "Δ Span@5", "Δ Fact@5"], ci_rows))
        rep.append("")

    if exp_audit:
        rep += [
            "### Context Expansion Displacement Audit (`G_dynamic_full` vs `F_dynamic_no_expand`)",
            f"- Test queries with ≥1 neighbor chunk injected into top-5: **`{exp_audit['test_queries_with_injected_top5']}/{exp_audit['test_queries_total']}`** (mean `{exp_audit['test_mean_injected_top5']}`, max `{exp_audit['test_max_injected_top5']}`).",
            f"- `Span@5` **helped**: `{exp_audit['test_span_cov_5_helped_count']}` test query | **hurt (displaced)**: `{exp_audit['test_span_cov_5_hurt_count']}` test queries.",
            f"- Root cause: `{exp_audit['note']}`",
            "",
        ]

    if cat_test:
        rep += ["### Test-Split Performance by Category (`A`, `B`, `C`, `G`)", ""]
        rep.append(md_table(
            ["Category", "Experiment", "n", "MRR", "R@5", "Span@5", "Fact@5", "Tok@5"],
            [[r["category"], r["experiment"], r["n"], fmt(r["doc_mrr"]), fmt(r["doc_recall_5"]), fmt(r["span_cov_5"]), fmt(r["fact_recall_5"]), fmt(r["context_tokens_5"], 0)] for r in cat_test],
        ))
        rep.append("")

    rep += ["## 4. Answer Generation & Independent Judge Metrics (`llama3.2:3b` gen, `llama3.1:8b` judge)", ""]
    if ans_sum:
        rep.append(md_table(
            ["Experiment", "n", "Corr (all)", "Corr (ans)", "Rel", "Faith", "Cmp Comp", "Beh OK", "Unsup Rate", "Cit Prec", "Cit Cov", "Abs OK", "Over-Abs", "Part Acc", "Clarify", "False Ver.", "Med Gen s"],
            [[
                r["experiment"], r["n_questions"], fmt(r["judge_correctness_all"]), fmt(r["judge_correctness_answerable"]),
                fmt(r["judge_relevance_all"]), fmt(r["judge_faithfulness_all"]), fmt(r["judge_comparison_completeness"]),
                fmt(r["judge_behavior_ok_rate"]), fmt(r["unsupported_claim_rate"]),
                fmt(r["citation_doc_precision"]), fmt(r["citation_coverage_answerable"]),
                fmt(r["correct_abstention_rate"]), fmt(r["over_abstention_rate"]),
                fmt(r["partial_evidence_accuracy"]), fmt(r["ambiguity_clarify_rate"]),
                f"{r['false_verified_count']}/{r['n_verified_badge']} ({fmt(r['false_verified_rate'])})",
                f"{fnum(r['median_gen_ms'])/1000:.1f}",
            ] for r in ans_sum],
        ))
        rep.append("")

    rep += ["## 5. Best-Performing Strategy per Metric", ""]
    w_rows = []
    if all(e in by_exp for e in ("A_fixed_shared", "B_semantic_shared", "C_dynamic_shared", "G_dynamic_full")):
        for label, mk, hib in [
            ("Doc MRR (test)", "doc_mrr", True),
            ("Doc Recall@3 (test)", "doc_recall_3", True),
            ("Doc Recall@5 (test)", "doc_recall_5", True),
            ("Doc nDCG@10 (test)", "doc_ndcg_10", True),
            ("Span Coverage@5 (test)", "span_cov_5", True),
            ("Fact Recall@5 (test)", "fact_recall_5", True),
            ("Multi-Doc Span Cov@5 (test)", "multidoc_span_cov_5", True),
            ("Context Tokens@5 (lower=compact)", "context_tokens_5", False),
            ("Median Warm Latency ms (lower=faster)", "median_total_ms", False),
        ]:
            w_rows.append(winner_row(label, [(e, fnum(by_exp[e].get(mk)) if by_exp[e].get(mk) else None) for e in ("A_fixed_shared", "B_semantic_shared", "C_dynamic_shared", "G_dynamic_full")], hib))
    if ans_sum:
        for label, mk, hib in [
            ("Judge Correctness (all)", "judge_correctness_all", True),
            ("Judge Relevance (all)", "judge_relevance_all", True),
            ("Judge Faithfulness (all)", "judge_faithfulness_all", True),
            ("Behavior OK Rate", "judge_behavior_ok_rate", True),
            ("False Verified Rate (lower=better)", "false_verified_rate", False),
            ("Correct Abstention Rate", "correct_abstention_rate", True),
        ]:
            w_rows.append(winner_row(label, [(r["experiment"], fnum(r.get(mk)) if r.get(mk) != "" else None) for r in ans_sum], hib))
    rep.append(md_table(["Metric", "Winner", "Best Value"], w_rows))
    rep.append("")

    rep += [
        "## 6. Generated Plots",
        "- `plots/retrieval_comparison_test.svg`",
        "- `plots/chunk_size_distributions.svg`",
        "- `plots/ablation_comparison.svg`",
        "- `plots/latency_breakdown.svg`",
        "- `plots/answer_quality_comparison.svg`",
        "- `side_by_side_comparison.md`",
        "- `failure_analysis.md`",
    ]
    (OUT / "REPORT.md").write_text("\n".join(rep) + "\n", encoding="utf-8")

    # --- PAPER RESULTS & DISCUSSION SECTION ---
    prs = [
        "# Results and Discussion (Draft from Measured `paper_eval_v1` Data)",
        "",
        "## Experimental Setup",
        "We evaluated three chunking strategies—**Fixed-size** (`180` words, `30`-word overlap), **Semantic/structure-aware** (`target=180`, `min=60`, `max=260`, cosine shift threshold `0.55`), and the proposed **Context-Aware Dynamic** chunker (structure-aware boundaries, PDF noise filtering, row-wise table splitting with repeated headers, parent-intro merging, and lexical coherence splitting)—on six peer-reviewed RAG research PDFs (`research paper1.pdf`–`6.pdf`). A 150-question dataset (`30` development, `120` held-out test) spanning 12 categories was constructed with 235 verbatim-verified gold evidence spans; a separate 20-question condition includes `firstreview2.docx`. All strategies share identical embeddings (`all-MiniLM-L6-v2`), hybrid FAISS+BM25 retrieval (`candidate_k=30`), cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`), and generation (`llama3.2:3b` via Ollama). Answer quality was judged independently by `llama3.1:8b` (distinct from the generator's internal verifier).",
        "",
        "## Corpus Representation and Efficiency",
    ]
    if chunk_stats:
        cs_map = {r["strategy"]: r for r in chunk_stats}
        for s in ("fixed_size", "semantic_structure", "dynamic"):
            if s in cs_map:
                r = cs_map[s]
                prs.append(f"- **{s}:** `{r['num_chunks']}` chunks (mean `{r['mean_words']}` words, min/max `{r['min_words']}/{r['max_words']}`, `<40w`: `{r['chunks_lt_40w']}`, `>300w`: `{r['chunks_gt_300w']}`, `≤1w`: `{r['chunks_le_1w']}`).")
    prs += [
        "",
        "## Retrieval, Evidence Coverage, and Ablations (Held-out Test Split)",
    ]
    if ret_test:
        for r in ret_test:
            prs.append(
                f"- **{r['experiment']}:** MRR `{fmt(r['doc_mrr'])}`, R@3 `{fmt(r['doc_recall_3'])}`, R@5 `{fmt(r['doc_recall_5'])}`, "
                f"nDCG@10 `{fmt(r['doc_ndcg_10'])}`, Span@5 `{fmt(r['span_cov_5'])}`, Fact@5 `{fmt(r['fact_recall_5'])}`, "
                f"ContextTokens@5 `{fmt(r['context_tokens_5'], 0)}`, Median Latency `{fmt(r['median_total_ms'], 1)} ms`."
            )
    prs += [
        "",
        "## Answer Quality and Verification Honesty",
    ]
    if ans_sum:
        for r in ans_sum:
            prs.append(
                f"- **{r['experiment']}:** Correctness `{fmt(r['judge_correctness_all'])}`, Relevance `{fmt(r['judge_relevance_all'])}`, "
                f"Faithfulness `{fmt(r['judge_faithfulness_all'])}`, Behavior OK `{fmt(r['judge_behavior_ok_rate'])}`, "
                f"False Verified `{r['false_verified_count']}/{r['n_verified_badge']}` (`{fmt(r['false_verified_rate'])}`), "
                f"Abstention OK `{fmt(r['correct_abstention_rate'])}`, Over-Abstention `{fmt(r['over_abstention_rate'])}`."
            )
    prs += [
        "",
        "## Key Threats to Validity and Limitations",
        "1. **Small, correlated corpus:** Six research papers on closely related RAG topics share vocabulary (e.g., `BM25`, `RAG`, `DPR`, `Wikipedia`), causing strong lexical overlap across papers and correlated errors across questions.",
        "2. **Provisional labels:** All 170 questions and 235 spans were agent-authored and programmatically verified for verbatim presence, but still require independent human review before camera-ready submission.",
        "3. **Semantic baseline configuration:** The default `similarity_threshold=0.55` on `all-MiniLM-L6-v2` produces aggressive over-segmentation; tuning it on dev data would give a stronger semantic baseline.",
        "4. **Automated judge & 3B generator:** Using `llama3.1:8b` as an independent judge removes self-verification circularity, yet small-model LLM judges carry prompt sensitivity and should be calibrated against human annotations.",
        "5. **Hardware & timing:** Measurements reflect local CPU-heavy retrieval/reranking and local Ollama inference; warm cached BM25 scores are identical to fresh BM25 scoring while isolating query latency.",
        "6. **Statistical power:** Because 120 test questions share only 6 source documents, paired bootstrap CIs capture question-level variation but may understate document-level variance.",
    ]
    (OUT / "paper_results_section.md").write_text("\n".join(prs) + "\n", encoding="utf-8")
    print("Generated all SVG plots and Markdown reports in", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
