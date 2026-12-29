# Failure-Case Analysis (`paper_eval_v1`)

Automatically extracted from measured retrieval and answer-evaluation artifacts.

## 1. Retrieval Cases Where Proposed `G_dynamic_full` Trailed `A_fixed_shared` (32 cases)

- **Q075** (`multi_doc_comparison`): Gold=['research paper5.pdf', 'research paper6.pdf'] | MRR A=1.0 vs G=0.25 (Δ=-0.750) | Span@5 A=1.0 vs G=0.0 (Δ=-1.000) | Top docs G=['research paper3.pdf', 'research paper2.pdf', 'research paper4.pdf', 'research paper5.pdf']
- **Q070** (`multi_doc_comparison`): Gold=['research paper1.pdf', 'research paper6.pdf'] | MRR A=1.0 vs G=0.25 (Δ=-0.750) | Span@5 A=0.3333 vs G=0.0 (Δ=-0.333) | Top docs G=['research paper2.pdf', 'research paper5.pdf', 'research paper3.pdf', 'research paper6.pdf']
- **Q010** (`single_doc_factual`): Gold=['research paper3.pdf'] | MRR A=1.0 vs G=0.3333 (Δ=-0.667) | Span@5 A=0.0 vs G=0.0 (Δ=+0.000) | Top docs G=['research paper6.pdf', 'research paper2.pdf', 'research paper3.pdf']
- **Q093** (`multi_passage`): Gold=['research paper1.pdf'] | MRR A=1.0 vs G=0.3333 (Δ=-0.667) | Span@5 A=0.5 vs G=0.5 (Δ=+0.000) | Top docs G=['research paper6.pdf', 'research paper2.pdf', 'research paper1.pdf']
- **Q120** (`partially_answerable`): Gold=['research paper3.pdf'] | MRR A=1.0 vs G=0.3333 (Δ=-0.667) | Span@5 A=1.0 vs G=1.0 (Δ=+0.000) | Top docs G=['research paper1.pdf', 'research paper4.pdf', 'research paper3.pdf', 'research paper6.pdf']
- **Q085** (`multi_hop`): Gold=['research paper3.pdf', 'research paper4.pdf'] | MRR A=1.0 vs G=0.5 (Δ=-0.500) | Span@5 A=0.5 vs G=0.0 (Δ=-0.500) | Top docs G=['research paper5.pdf', 'research paper4.pdf', 'research paper6.pdf', 'research paper3.pdf']
- **Q020** (`single_doc_factual`): Gold=['research paper5.pdf'] | MRR A=1.0 vs G=0.5 (Δ=-0.500) | Span@5 A=1.0 vs G=1.0 (Δ=+0.000) | Top docs G=['research paper2.pdf', 'research paper5.pdf', 'research paper1.pdf']
- **Q023** (`single_doc_factual`): Gold=['research paper6.pdf'] | MRR A=1.0 vs G=0.5 (Δ=-0.500) | Span@5 A=0.5 vs G=0.5 (Δ=+0.000) | Top docs G=['research paper3.pdf', 'research paper6.pdf']

## 2. Retrieval Cases Where Proposed `G_dynamic_full` Beat `A_fixed_shared` (12 cases)

- **Q133** (`conflicting_or_tradeoff`): Gold=['research paper5.pdf', 'research paper1.pdf'] | MRR A=0.5 vs G=1.0 (Δ=+0.500) | Span@5 A=0.0 vs G=0.5 (Δ=+0.500) | Top docs A=['research paper6.pdf', 'research paper5.pdf', 'research paper3.pdf'] vs G=['research paper5.pdf', 'research paper6.pdf', 'research paper3.pdf']
- **Q068** (`multi_doc_comparison`): Gold=['research paper2.pdf', 'research paper6.pdf'] | MRR A=0.5 vs G=1.0 (Δ=+0.500) | Span@5 A=0.0 vs G=0.5 (Δ=+0.500) | Top docs A=['research paper1.pdf', 'research paper2.pdf', 'research paper6.pdf'] vs G=['research paper6.pdf', 'research paper2.pdf', 'research paper5.pdf', 'research paper3.pdf']
- **Q008** (`single_doc_factual`): Gold=['research paper2.pdf'] | MRR A=0.5 vs G=1.0 (Δ=+0.500) | Span@5 A=0.75 vs G=1.0 (Δ=+0.250) | Top docs A=['research paper1.pdf', 'research paper2.pdf', 'research paper6.pdf'] vs G=['research paper2.pdf', 'research paper6.pdf', 'research paper5.pdf', 'research paper1.pdf']
- **Q078** (`multi_doc_comparison`): Gold=['research paper1.pdf', 'research paper3.pdf', 'research paper6.pdf'] | MRR A=0.5 vs G=1.0 (Δ=+0.500) | Span@5 A=0.3333 vs G=0.3333 (Δ=+0.000) | Top docs A=['research paper5.pdf', 'research paper1.pdf', 'research paper3.pdf', 'research paper6.pdf'] vs G=['research paper1.pdf', 'research paper6.pdf', 'research paper2.pdf', 'research paper3.pdf']
- **Q004** (`single_doc_factual`): Gold=['research paper1.pdf'] | MRR A=0.5 vs G=1.0 (Δ=+0.500) | Span@5 A=1.0 vs G=1.0 (Δ=+0.000) | Top docs A=['research paper2.pdf', 'research paper1.pdf', 'research paper6.pdf'] vs G=['research paper1.pdf', 'research paper2.pdf', 'research paper3.pdf', 'research paper6.pdf']
- **Q117** (`partially_answerable`): Gold=['research paper1.pdf'] | MRR A=1.0 vs G=1.0 (Δ=+0.000) | Span@5 A=0.0 vs G=1.0 (Δ=+1.000) | Top docs A=['research paper1.pdf', 'research paper6.pdf'] vs G=['research paper1.pdf', 'research paper6.pdf', 'research paper3.pdf']
- **Q019** (`single_doc_factual`): Gold=['research paper5.pdf'] | MRR A=0.5 vs G=0.5 (Δ=+0.000) | Span@5 A=0.0 vs G=1.0 (Δ=+1.000) | Top docs A=['research paper6.pdf', 'research paper5.pdf', 'research paper3.pdf', 'research paper1.pdf'] vs G=['research paper6.pdf', 'research paper5.pdf', 'research paper3.pdf', 'research paper1.pdf']
- **Q084** (`multi_hop`): Gold=['research paper1.pdf', 'research paper2.pdf'] | MRR A=1.0 vs G=1.0 (Δ=+0.000) | Span@5 A=0.0 vs G=0.5 (Δ=+0.500) | Top docs A=['research paper2.pdf', 'research paper1.pdf'] vs G=['research paper2.pdf', 'research paper1.pdf']

## 3. False Verified Cases (Generator Badge=`Verified`, Independent Judge Flagged) (7 cases)

- **Q008** | `G_dynamic_full` | `single_doc_factual` | faith=1.0 rel=0.0 corr=0.0 | _The candidate answer only partially addresses the question and does not follow the expected behavior of providing a complete list of datasets._
- **Q024** | `G_dynamic_full` | `single_doc_factual` | faith=1.0 rel=0.0 corr=0.0 | _The candidate answer incorrectly identifies the Retriever as the frontier model used to collect reflection-token supervision, when in fact the reference answer states that GPT-4 is used for this purpose._
- **Q052** | `B_semantic_shared` | `methodology` | faith=1.0 rel=0.0 corr=0.0 | _The candidate's answer does not accurately describe how paper 4 systematically varies the position of relevant information in multi-document QA._
- **Q056** | `G_dynamic_full` | `methodology` | faith=1.0 rel=0.0 corr=0.0 | _The candidate answer does not accurately describe how Ragas extracts context relevance, and instead provides a definition of faithfulness._
- **Q068** | `G_dynamic_full` | `multi_doc_comparison` | faith=1.0 rel=0.0 corr=0.0 | _The candidate failed to directly address the question and requested subjects, instead providing a summary of unrelated papers._
- **Q072** | `B_semantic_shared` | `multi_doc_comparison` | faith=1.0 rel=0.0 corr=0.0 | _The candidate's answer does not directly address the question and requested subjects, and instead provides unrelated information from research paper3.pdf._
- **Q128** | `B_semantic_shared` | `ambiguous` | faith=1.0 rel=0.0 corr=0.0 | _The candidate failed to address the ambiguity in the question and instead provided a summary of related documents._
