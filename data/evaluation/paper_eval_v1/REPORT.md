# Research Evaluation Report: Context-Aware RAG with Dynamic Document Chunking (`paper_eval_v1`)

> **Annotation Notice:** All `170` questions (`150` six-paper + `20` review-condition) carry `provisional_agent_authored_requires_human_review`. All `235` gold evidence spans were verified verbatim inside the extracted records.

## 1. Corpus & Chunking Statistics

| Strategy | Chunks | Mean w | Median w | P95 w | Min/Max w | ≤1w | <40w | >300w | Tables | Index KB |
|---|---|---|---|---|---|---|---|---|---|---|
| fixed_size | 438 | 179.04 | 180.0 | 180.0 | 41/180 | 0 | 0 | 0 | 0 | 657.0 |
| semantic_structure | 1008 | 64.44 | 62.0 | 77.0 | 1/2105 | 8 | 106 | 6 | 34 | 1512.0 |
| dynamic | 492 | 149.06 | 146.5 | 246.0 | 11/353 | 0 | 22 | 1 | 48 | 738.0 |
| dynamic_plus_review | 509 | 147.1 | 146 | 245.6 | 11/353 | 0 | 24 | 1 | 48 | 763.5 |

### Index Build Time Breakdown
| Strategy | Chunk (s) | Embed (s) | Write (s) | Total Build (s) | Metadata KB |
|---|---|---|---|---|---|
| fixed_size | 0.0237 | 13.0785 | 0.0159 | 13.1181 | 1331.7 |
| semantic_structure | 19.6972 | 15.9868 | 0.0625 | 35.7465 | 3282.8 |
| dynamic | 0.2818 | 13.8223 | 0.0184 | 14.1225 | 1541.3 |
| dynamic_plus_review | 0.2433 | 14.573 | 0.0213 | 14.8376 | 1584.4 |

## 2. Retrieval & Ablation Metrics (Held-out Test Split, n=120)

| Experiment | P@3 | R@3 | R@5 | R@10 | MRR | nDCG@5 | nDCG@10 | Span@3 | Span@5 | Span@10 | Fact@5 | MD-Cov@5 | Tok@5 | Med ms | P95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_fixed_shared | 0.393 | 0.918 | 0.968 | 0.968 | 0.941 | 0.926 | 0.926 | 0.598 | 0.656 | 0.772 | 0.726 | 0.425 | 1197 | 2213.2 | 2721.0 |
| B_semantic_shared | 0.407 | 0.943 | 0.950 | 0.950 | 0.907 | 0.901 | 0.901 | 0.512 | 0.603 | 0.716 | 0.665 | 0.345 | 456 | 998.8 | 1726.3 |
| C_dynamic_shared | 0.393 | 0.920 | 0.945 | 0.945 | 0.911 | 0.901 | 0.901 | 0.594 | 0.675 | 0.796 | 0.752 | 0.425 | 1067 | 2171.3 | 2786.2 |
| D_dynamic_no_rerank | 0.380 | 0.888 | 0.977 | 0.990 | 0.844 | 0.864 | 0.870 | 0.477 | 0.572 | 0.708 | 0.681 | 0.299 | 1082 | 17.1 | 35.5 |
| E_dynamic_no_bm25 | 0.390 | 0.915 | 0.950 | 0.955 | 0.871 | 0.877 | 0.880 | 0.542 | 0.618 | 0.722 | 0.700 | 0.362 | 1072 | 1321.5 | 1640.8 |
| F_dynamic_no_expand | 0.383 | 0.898 | 0.985 | 0.990 | 0.870 | 0.887 | 0.889 | 0.540 | 0.627 | 0.765 | 0.715 | 0.356 | 1087 | 2156.3 | 3136.7 |
| G_dynamic_full | 0.383 | 0.898 | 0.985 | 0.990 | 0.870 | 0.887 | 0.889 | 0.501 | 0.592 | 0.745 | 0.700 | 0.339 | 1080 | 2325.8 | 3198.7 |

## 3. Paired 95% Bootstrap Confidence Intervals (Test Split, 2,000 resamples)

| Comparison (B − A) | Δ MRR | Δ R@5 | Δ nDCG@10 | Δ Span@5 | Δ Fact@5 |
|---|---|---|---|---|---|
| C_dynamic_shared_minus_A_fixed_shared | -0.030 [-0.062, -0.000] | -0.023 [-0.057, +0.007] | -0.025 [-0.054, +0.001] | +0.019 [-0.041, +0.083] | +0.026 [-0.021, +0.081] |
| C_dynamic_shared_minus_B_semantic_shared | +0.004 [-0.038, +0.046] | -0.005 [-0.035, +0.022] | -0.000 [-0.034, +0.033] | +0.072 [-0.007, +0.147] | +0.087 [+0.018, +0.151] |
| F_dynamic_no_expand_minus_C_dynamic_shared | -0.041 [-0.080, -0.004] | +0.040 [+0.010, +0.077] | -0.011 [-0.046, +0.021] | -0.048 [-0.112, +0.013] | -0.037 [-0.090, +0.014] |
| F_dynamic_no_expand_minus_D_dynamic_no_rerank | +0.026 [-0.009, +0.063] | +0.008 [-0.010, +0.027] | +0.019 [-0.005, +0.046] | +0.055 [-0.002, +0.113] | +0.034 [-0.018, +0.092] |
| F_dynamic_no_expand_minus_E_dynamic_no_bm25 | -0.001 [-0.041, +0.037] | +0.035 [+0.007, +0.068] | +0.010 [-0.022, +0.041] | +0.008 [-0.060, +0.073] | +0.015 [-0.038, +0.073] |
| G_dynamic_full_minus_F_dynamic_no_expand | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.035 [-0.075, -0.005] | -0.015 [-0.045, +0.013] |
| G_dynamic_full_minus_A_fixed_shared | -0.070 [-0.120, -0.024] | +0.017 [-0.003, +0.040] | -0.037 [-0.071, -0.003] | -0.064 [-0.138, +0.005] | -0.026 [-0.087, +0.035] |
| G_dynamic_full_minus_B_semantic_shared | -0.036 [-0.091, +0.016] | +0.035 [+0.008, +0.063] | -0.012 [-0.055, +0.029] | -0.011 [-0.108, +0.078] | +0.035 [-0.038, +0.108] |

### Context Expansion Displacement Audit (`G_dynamic_full` vs `F_dynamic_no_expand`)
- Test queries with ≥1 neighbor chunk injected into top-5: **`61/120`** (mean `0.683`, max `3`).
- `Span@5` **helped**: `1` test query | **hurt (displaced)**: `6` test queries.
- Root cause: `_expand_context() appends neighbor chunks right after each anchor chunk using context_similarity_score (without setting expanded_context=True), so mean_expanded_chunks_5 reported 0 in retrieval_metrics_*.csv. True neighbor-injection counts derived by diffing top-5 chunk_ids between F_dynamic_no_expand and G_dynamic_full are recorded here.`

### Test-Split Performance by Category (`A`, `B`, `C`, `G`)

| Category | Experiment | n | MRR | R@5 | Span@5 | Fact@5 | Tok@5 |
|---|---|---|---|---|---|---|---|
| ambiguous | A_fixed_shared | 5 | — | — | — | — | 1197 |
| ambiguous | B_semantic_shared | 5 | — | — | — | — | 374 |
| ambiguous | C_dynamic_shared | 5 | — | — | — | — | 1085 |
| ambiguous | G_dynamic_full | 5 | — | — | — | — | 976 |
| conflicting_or_tradeoff | A_fixed_shared | 4 | 0.708 | 0.750 | 0.250 | 0.500 | 1197 |
| conflicting_or_tradeoff | B_semantic_shared | 4 | 0.708 | 0.625 | 0.250 | 0.375 | 409 |
| conflicting_or_tradeoff | C_dynamic_shared | 4 | 0.833 | 0.750 | 0.250 | 0.625 | 1124 |
| conflicting_or_tradeoff | G_dynamic_full | 4 | 0.833 | 0.750 | 0.375 | 0.625 | 1131 |
| explanation | A_fixed_shared | 15 | 1.000 | 1.000 | 0.900 | 0.894 | 1197 |
| explanation | B_semantic_shared | 15 | 1.000 | 1.000 | 0.933 | 0.811 | 448 |
| explanation | C_dynamic_shared | 15 | 0.967 | 1.000 | 0.933 | 0.933 | 1082 |
| explanation | G_dynamic_full | 15 | 0.933 | 1.000 | 0.933 | 0.911 | 1094 |
| informal_misspelled | A_fixed_shared | 6 | 1.000 | 1.000 | 0.722 | 0.833 | 1197 |
| informal_misspelled | B_semantic_shared | 6 | 1.000 | 1.000 | 0.667 | 0.778 | 450 |
| informal_misspelled | C_dynamic_shared | 6 | 0.917 | 1.000 | 0.722 | 0.833 | 1035 |
| informal_misspelled | G_dynamic_full | 6 | 0.917 | 1.000 | 0.667 | 0.833 | 1043 |
| methodology | A_fixed_shared | 15 | 1.000 | 1.000 | 0.867 | 0.833 | 1197 |
| methodology | B_semantic_shared | 15 | 0.933 | 1.000 | 0.600 | 0.644 | 483 |
| methodology | C_dynamic_shared | 15 | 1.000 | 1.000 | 0.733 | 0.767 | 1084 |
| methodology | G_dynamic_full | 15 | 0.933 | 1.000 | 0.600 | 0.778 | 1101 |
| missing_named_entity | A_fixed_shared | 6 | — | — | — | — | 1197 |
| missing_named_entity | B_semantic_shared | 6 | — | — | — | — | 393 |
| missing_named_entity | C_dynamic_shared | 6 | — | — | — | — | 1001 |
| missing_named_entity | G_dynamic_full | 6 | — | — | — | — | 1033 |
| multi_doc_comparison | A_fixed_shared | 14 | 0.893 | 0.929 | 0.333 | 0.452 | 1197 |
| multi_doc_comparison | B_semantic_shared | 14 | 0.821 | 0.833 | 0.286 | 0.375 | 445 |
| multi_doc_comparison | C_dynamic_shared | 14 | 0.792 | 0.857 | 0.321 | 0.405 | 1084 |
| multi_doc_comparison | G_dynamic_full | 14 | 0.804 | 0.964 | 0.167 | 0.292 | 1138 |
| multi_hop | A_fixed_shared | 10 | 1.000 | 0.883 | 0.550 | 0.692 | 1197 |
| multi_hop | B_semantic_shared | 10 | 0.900 | 0.883 | 0.383 | 0.558 | 591 |
| multi_hop | C_dynamic_shared | 10 | 0.933 | 0.850 | 0.567 | 0.758 | 1086 |
| multi_hop | G_dynamic_full | 10 | 0.900 | 1.000 | 0.533 | 0.692 | 1104 |
| multi_passage | A_fixed_shared | 10 | 0.950 | 1.000 | 0.700 | 0.767 | 1197 |
| multi_passage | B_semantic_shared | 10 | 0.950 | 1.000 | 0.600 | 0.750 | 593 |
| multi_passage | C_dynamic_shared | 10 | 0.933 | 1.000 | 0.700 | 0.717 | 1055 |
| multi_passage | G_dynamic_full | 10 | 0.853 | 1.000 | 0.500 | 0.583 | 1118 |
| partially_answerable | A_fixed_shared | 6 | 1.000 | 1.000 | 0.667 | 0.833 | 1197 |
| partially_answerable | B_semantic_shared | 6 | 0.917 | 1.000 | 0.667 | 0.833 | 418 |
| partially_answerable | C_dynamic_shared | 6 | 1.000 | 1.000 | 0.667 | 0.833 | 1186 |
| partially_answerable | G_dynamic_full | 6 | 0.805 | 1.000 | 0.833 | 1.000 | 1026 |
| single_doc_factual | A_fixed_shared | 20 | 0.863 | 1.000 | 0.629 | 0.688 | 1197 |
| single_doc_factual | B_semantic_shared | 20 | 0.867 | 1.000 | 0.721 | 0.758 | 466 |
| single_doc_factual | C_dynamic_shared | 20 | 0.850 | 0.950 | 0.800 | 0.838 | 1021 |
| single_doc_factual | G_dynamic_full | 20 | 0.829 | 1.000 | 0.650 | 0.717 | 1036 |
| unanswerable | A_fixed_shared | 9 | — | — | — | — | 1197 |
| unanswerable | B_semantic_shared | 9 | — | — | — | — | 259 |
| unanswerable | C_dynamic_shared | 9 | — | — | — | — | 1031 |
| unanswerable | G_dynamic_full | 9 | — | — | — | — | 1085 |

## 4. Answer Generation & Independent Judge Metrics (`llama3.2:3b` gen, `llama3.1:8b` judge)

| Experiment | n | Corr (all) | Corr (ans) | Rel | Faith | Cmp Comp | Beh OK | Unsup Rate | Cit Prec | Cit Cov | Abs OK | Over-Abs | Part Acc | Clarify | False Ver. | Med Gen s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_fixed_shared | 36 | 0.583 | 0.496 | 0.689 | 0.939 | 0.460 | 0.694 | 0.000 | 0.764 | 0.783 | 1.000 | 0.148 | 0.500 | 0.000 | 0/17 (0.000) | 13.1 |
| B_semantic_shared | 36 | 0.542 | 0.481 | 0.628 | 0.939 | 0.867 | 0.639 | 0.028 | 0.917 | 0.897 | 1.000 | 0.222 | 0.500 | 0.000 | 3/17 (0.176) | 8.5 |
| G_dynamic_full | 36 | 0.569 | 0.481 | 0.650 | 0.961 | 0.900 | 0.667 | 0.000 | 0.856 | 0.889 | 1.000 | 0.222 | 0.000 | 1.000 | 4/20 (0.200) | 8.9 |

## 5. Best-Performing Strategy per Metric

| Metric | Winner | Best Value |
|---|---|---|
| Doc MRR (test) | A_fixed_shared | 0.9408 |
| Doc Recall@3 (test) | B_semantic_shared | 0.9433 |
| Doc Recall@5 (test) | G_dynamic_full | 0.9850 |
| Doc nDCG@10 (test) | A_fixed_shared | 0.9261 |
| Span Coverage@5 (test) | C_dynamic_shared | 0.6750 |
| Fact Recall@5 (test) | C_dynamic_shared | 0.7518 |
| Multi-Doc Span Cov@5 (test) | A_fixed_shared | 0.4253 |
| Context Tokens@5 (lower=compact) | B_semantic_shared | 456.2817 |
| Median Warm Latency ms (lower=faster) | B_semantic_shared | 998.8100 |
| Judge Correctness (all) | A_fixed_shared | 0.5833 |
| Judge Relevance (all) | A_fixed_shared | 0.6889 |
| Judge Faithfulness (all) | G_dynamic_full | 0.9611 |
| Behavior OK Rate | A_fixed_shared | 0.6944 |
| False Verified Rate (lower=better) | A_fixed_shared | 0.0000 |
| Correct Abstention Rate | A_fixed_shared | 1.0000 |

## 6. Generated Plots
- `plots/retrieval_comparison_test.svg`
- `plots/chunk_size_distributions.svg`
- `plots/ablation_comparison.svg`
- `plots/latency_breakdown.svg`
- `plots/answer_quality_comparison.svg`
- `side_by_side_comparison.md`
- `failure_analysis.md`
