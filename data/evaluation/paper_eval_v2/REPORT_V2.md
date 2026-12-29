# Paper Evaluation v2 Report — Architectural Improvements & Unseen Validation

All `paper_eval_v1` artifacts are preserved untouched. Results below report measured outputs only.

## 1. Context Expansion & Query-Aware Selection Ablation

### A. Unseen Validation Set (`unseen_v2`, n=30, 42 verified gold spans)
| Experiment | MRR | R@3 | R@5 | nDCG@10 | Span@5 | Fact@5 | Tok@5 | Added Tok | Displaced | Expanded | Med ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_fixed_shared | 0.923 | 0.981 | 1.000 | 0.945 | 0.776 | 0.853 | 1197 | 0 | 0/30 | 0/30 | 2152.9 |
| C_dynamic_shared | 0.942 | 0.981 | 0.981 | 0.944 | 0.769 | 0.827 | 1128 | 0 | 0/30 | 0/30 | 2085.1 |
| F_v2_no_expand | 0.955 | 0.981 | 1.000 | 0.965 | 0.731 | 0.827 | 1143 | 0 | 0/30 | 0/30 | 2084.9 |
| G_legacy_interleave | 0.955 | 0.981 | 1.000 | 0.965 | 0.731 | 0.769 | 1093 | 0 | 22/30 | 25/30 | 2254.5 |
| G_v2_attach | 0.955 | 0.981 | 1.000 | 0.965 | 0.750 | 0.846 | 1366 | 223 | 0/30 | 21/30 | 2194.6 |

### B. Held-out Regression Check (`v1_test_regression`, n=120)
| Experiment | MRR | R@3 | R@5 | nDCG@10 | Span@5 | Fact@5 | Tok@5 | Added Tok | Displaced | Expanded | Med ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_fixed_shared | 0.941 | 0.918 | 0.968 | 0.926 | 0.656 | 0.726 | 1197 | 0 | 0/120 | 0/120 | 2242.1 |
| C_dynamic_shared | 0.911 | 0.920 | 0.945 | 0.901 | 0.675 | 0.752 | 1067 | 0 | 0/120 | 0/120 | 2129.7 |
| F_v2_no_expand | 0.901 | 0.920 | 0.980 | 0.911 | 0.670 | 0.760 | 1096 | 0 | 0/120 | 0/120 | 2120.8 |
| G_legacy_interleave | 0.901 | 0.920 | 0.980 | 0.911 | 0.632 | 0.733 | 1080 | 0 | 66/120 | 76/120 | 2276.9 |
| G_v2_attach | 0.901 | 0.920 | 0.980 | 0.911 | 0.685 | 0.775 | 1267 | 171 | 0/120 | 68/120 | 2247.7 |

### C. Before vs After Calibration of `select_passages()` (`v1_test`, n=120)
| Pipeline | MRR | R@3 | R@5 | nDCG@10 | Span@5 | Fact@5 | Tok@5 |
|---|---|---|---|---|---|---|---|
| v1 `F_dynamic_no_expand` | 0.870 | 0.898 | 0.985 | 0.889 | 0.627 | 0.715 | 1087 |
| v2 `F_v2_no_expand` | 0.901 | 0.920 | 0.980 | 0.911 | 0.670 | 0.760 | 1096 |
| v1 `G_dynamic_full` (legacy) | 0.870 | 0.898 | 0.985 | 0.889 | 0.592 | 0.700 | 1080 |
| v2 `G_v2_attach` | 0.901 | 0.920 | 0.980 | 0.911 | 0.685 | 0.775 | 1267 |

## 2. Paired 95% Bootstrap Confidence Intervals (`paper_eval_v2`, 2,000 resamples)

### `unseen_v2`
| Comparison (B − A) | Δ MRR | Δ R@5 | Δ Span@5 | Δ Fact@5 | Δ Tok@5 |
|---|---|---|---|---|---|
| G_legacy_interleave_minus_F_v2_no_expand | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [-0.058, +0.058] | -0.058 [-0.173, +0.038] | -49.777 [-84.797, -15.406] |
| G_v2_attach_minus_F_v2_no_expand | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.019 [+0.000, +0.058] | +0.019 [+0.000, +0.058] | +223.000 [+153.570, +297.214] |
| G_v2_attach_minus_G_legacy_interleave | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.019 [+0.000, +0.058] | +0.077 [+0.000, +0.173] | +272.777 [+186.429, +365.609] |
| F_v2_no_expand_minus_C_dynamic_shared | +0.013 [-0.019, +0.058] | +0.019 [+0.000, +0.058] | -0.038 [-0.135, +0.077] | +0.000 [-0.096, +0.096] | +15.013 [-46.939, +78.246] |
| G_v2_attach_minus_A_fixed_shared | +0.032 [-0.013, +0.096] | +0.000 [+0.000, +0.000] | -0.026 [-0.083, +0.026] | -0.006 [-0.083, +0.064] | +168.953 [+62.864, +279.122] |

### `v1_test_regression`
| Comparison (B − A) | Δ MRR | Δ R@5 | Δ Span@5 | Δ Fact@5 | Δ Tok@5 |
|---|---|---|---|---|---|
| G_legacy_interleave_minus_F_v2_no_expand | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.038 [-0.073, -0.010] | -0.027 [-0.057, +0.002] | -16.332 [-31.097, -1.982] |
| G_v2_attach_minus_F_v2_no_expand | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.015 [+0.000, +0.040] | +0.015 [+0.000, +0.035] | +170.907 [+134.255, +211.041] |
| G_v2_attach_minus_G_legacy_interleave | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.053 [+0.018, +0.095] | +0.042 [+0.015, +0.072] | +187.239 [+147.442, +230.264] |
| F_v2_no_expand_minus_C_dynamic_shared | -0.010 [-0.031, +0.009] | +0.035 [+0.012, +0.063] | -0.005 [-0.057, +0.047] | +0.008 [-0.029, +0.046] | +29.346 [+5.727, +52.143] |
| G_v2_attach_minus_A_fixed_shared | -0.040 [-0.073, -0.008] | +0.012 [-0.018, +0.037] | +0.029 [-0.038, +0.098] | +0.049 [-0.005, +0.103] | +70.093 [+22.812, +117.652] |

## 3. Live Answer Generation & Independent Judge (`llama3.2:3b` → `llama3.1:8b`)

| Subset / Version | n | Corr | Rel | Faith | Cmp Comp | Beh OK | Unsup | Cit Prec | Cit Cov | Abs OK | Over-Abs | Part Acc | Clarify | False Ver. | Med Gen s | Mean In Tok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 `G_dynamic_full` | 36 | 0.569 | 0.650 | 0.961 | 0.900 | 0.667 | 0.000 | 0.856 | 0.889 | 1.000 | 0.222 | 0.000 | 1.000 | 4/20 (0.200) | 8.9 | 1090 |
| v2 `unseen_v2` | 30 | 0.635 | 0.750 | 0.933 | 0.775 | 0.767 | 0.067 | 0.901 | 0.976 | 1.000 | 0.125 | 0.000 | 1.000 | 4/19 (0.210) | 10.0 | 1137 |
| v2 `fv_regression_7` | 7 | 0.400 | 0.543 | 0.800 | 0.000 | 0.429 | 0.143 | 0.528 | 0.667 | — | 0.000 | — | 1.000 | 3/5 (0.600) | 19.9 | 1207 |

### Post-Fix Multi-Doc Guard Re-check (`_missing_question_subjects` + explicit document filtering)

| Question | Status | Verified | Cited Files | Missing Disclosed | Latency (s) |
|---|---|---|---|---|---|
| Q068 | `partial` | False | research paper2.pdf | document 6 | 17.4 |
| Q072 | `partial` | False | research paper1.pdf | document 6 | 6.67 |
| U016 | `partial` | False | research paper5.pdf | document 1 | 6.92 |
| U025 | `partial` | False | research paper2.pdf, research paper1.pdf | Maverick | 24.31 |

### Unseen Document-Format Validation (`firstreview2.docx`)

| ID | Category | Question | Status | Expected | Latency (s) |
|---|---|---|---|---|---|
| D01 | single_doc_factual | What accuracy percentage did our system achieve? | `abstained` | `answer_grounded_no_fake_number` | 2.49 |
| D02 | methodology | How does hybrid retrieval work in our proposed system? | `verified` | `answer_grounded_with_citation` | 29.92 |
| D03 | missing_named_entity | Give about ChatGPT | `abstained` | `abstained` | 0.63 |
| D04 | partially_answerable | How is ChatGPT different from this project? | `partial` | `partial` | 10.1 |
| D05 | ambiguous | explain this | `clarification_needed` | `clarification_needed` | 0.0 |
| D06 | unanswerable | What is the capital of Japan? | `abstained` | `abstained` | 0.65 |

## 4. Honest Trade-offs & Remaining Limitations
- **Judge noise note:** Manual inspection of `unseen_v2_answers.md` and `v2_regression_check.md` revealed that `llama3.1:8b` mis-scored two factually accurate answers (`U008` listing all 3 RAG paradigms, and `Q024` identifying GPT-4 for reflection-token collection) as `corr=0.0`, while `U011` (swapped closed-book vs oracle definition) and `U005` (described dataset purpose rather than post-2022 cutoff rationale) were genuine generator/verification misses.
- **Token budget trade-off:** `G_v2_attach` eliminates anchor displacement (`0/30` and `0/120`) and improves `Span@5`/`Fact@5` significantly over legacy interleaving, at the cost of higher prompt token count (`+223` avg tokens on `unseen_v2`, `+171` on `v1_test_regression`) when selective expansion triggers.
- **Fixed-size baseline remains competitive on single-doc MRR (`v1_test`):** `A_fixed_shared` retains `MRR=0.941` vs `G_v2_attach` `0.901` on `v1_test`, while `G_v2_attach` leads on `unseen_v2` (`MRR=0.955` vs `0.923`, `R@5=1.000`, `nDCG@10=0.965` vs `0.945`) and leads `v1_test` on `R@5` (`0.980` vs `0.968`), `Span@5` (`0.685` vs `0.656`), and `Fact@5` (`0.775` vs `0.726`).
- **Provisional labels & small corpus:** Both `paper_eval_v1` and `unseen_v2` share the same 6 research PDFs and require human review of labels before camera-ready submission.

## 5. Generated Files
- `plots/expansion_ablation_v1_test.svg`
- `plots/unseen_v2_retrieval.svg`
- `unseen_v2_answers.md`
- `v2_regression_check.md`
- `bootstrap_cis_v2.json`
- `retrieval_v2_summary.csv`
- `answer_metrics_v2_summary.csv`
