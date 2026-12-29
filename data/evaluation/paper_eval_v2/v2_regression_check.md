# v2 Verification Check on the 7 Historical False-Verified Cases

Pipeline: `G_v2_attach` | Generator: `llama3.2:3b` | Judge: `llama3.1:8b`

## Q008 [single_doc_factual | answerable]
**Question:** Which five open-domain QA datasets are used to evaluate DPR in paper 2?
**Badge:** `source_excerpt` | **Cited:** research paper6.pdf | **Latency:** 16.29s | **In tok:** 1205
**Judge:** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate's answer does not address the question and requested subjects, and instead provides unrelated information from a different paper._

- We conduct evaluations of our SELF-RAG and diverse baselines on a range of downstream tasks, holistically evaluating outputs with metrics designed to assess overall correctness, factuality, and fluency. [1]
- Throughout these experiments, we conduct zero-shot evaluations, where we provide instructions describing tasks without few-shot demonstrations (Wei et al., 2022; Sanh et al., 2022). [1]

## Q024 [single_doc_factual | answerable]
**Question:** Which frontier model is used to collect reflection-token supervision for training Self-RAG's critic model?
**Badge:** `verified` | **Cited:** research paper6.pdf | **Latency:** 33.71s | **In tok:** 1391
**Judge:** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate's answer does not directly address the question and requested subjects, and does not follow the expected behavior of providing a specific answer to the question._

The critic model is trained using a pre-trained LM and is fine-tuned on a dataset of GPT-4 generated feedback to predict reflection tokens. [5]

The critic model is trained using the next token prediction loss, and the reflection tokens are used to update the training corpus. [4]

The reflection tokens are collected by prompting GPT-4 to generate reflection tokens for each input-output pair (x, y). [5]

The reflection tokens are used to customize the model's behavior to user preferences by leveraging segment-level beam search using the weighted linear sum of the reflection token probabilities as segment score. [3]

The reflection tokens are used to enable a customizable decoding algorithm to satisfy hard or soft constraints, which are defined by reflection token predictions. [3]

The reflection tokens are used to improve the overall performance of the model and to enable test-time model customizations. [3]

## Q052 [methodology | answerable]
**Question:** How does paper 4 systematically vary the position of relevant information in multi-document QA?
**Badge:** `verified` | **Cited:** research paper4.pdf | **Latency:** 27.24s | **In tok:** 1265
**Judge:** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer accurately describes the U-shaped performance curve, but could have been more precise in citing the relevant evidence._

• The position of relevant information in the input context leads to a U-shaped performance curve for language models, with performance being highest when the information occurs at the beginning or end of the context, and lower when it occurs in the middle (e.g., [1], [2], [4], [5]).

• However, query-aware contextualization does improve performance on the key-value retrieval task, suggesting that this approach can be effective in certain contexts (e.g., [5]).

## Q056 [methodology | answerable]
**Question:** How does Ragas extract context relevance in paper 5?
**Badge:** `verified` | **Cited:** research paper5.pdf, research paper3.pdf | **Latency:** 11.63s | **In tok:** 1029
**Judge:** corr=0.5 rel=1.0 faith=0.0 unsup=1 ok=False — _The candidate partially answers the question, but fails to provide a clear explanation of how Ragas extracts context relevance, and includes an unsupported claim from outside memory._

• The faithfulness of the answer is determined by whether the claims made in the answer can be inferred from the context [5].

• The context relevance is determined by the focus of the retrieved context, containing as little irrelevant information as possible [4].

• Ragas uses a prompt to evaluate the context relevance, which includes a definition of the quality metric [2].

## Q068 [multi_doc_comparison | answerable]
**Question:** Compare the retrievers used in paper 2 (DPR) and paper 6 (Self-RAG).
**Badge:** `verified` | **Cited:** research paper1.pdf, research paper2.pdf, research paper5.pdf | **Latency:** 19.90s | **In tok:** 1161
**Judge:** corr=0.5 rel=0.8 faith=0.8 unsup=0 ok=True — _The candidate partially answers the question by comparing the retrievers used in paper 2 (DPR) and paper 6 (Self-RAG), but fails to provide a complete comparison and relies on external knowledge from research paper1.pdf._

**research paper1.pdf:**
* The retriever used in RAG is initialized using DPR's retriever, which uses retrieval supervision on Natural Questions and TriviaQA [1].
* RAG demonstrates that neither a re-ranker nor extractive reader is necessary for state-of-the-art performance, unlike the DPR QA system which uses a BERT-based "crossencoder" to re-rank documents [1].

**research paper2.pdf:**
* The proposed model, Dense Passage Retriever (DPR), is exceptionally strong, outperforming BM25 and ORQA in Top-5 accuracy and end-to-end QA accuracy [3].

**research paper5.pdf:**
• The paper discusses the limitations of evaluating retrieval-augmented generation systems, including relying on perplexity on reference corpora and not being predictive of downstream performance [5].
• The authors present Ragas, a framework for automated assessment of retrieval-augmented generation systems, which addresses these limitations and provides an integration with popular frameworks like llama-index and Langchain [5].

## Q072 [multi_doc_comparison | answerable]
**Question:** Compare the training supervision signals in paper 1 and paper 6.
**Badge:** `verified` | **Cited:** research paper3.pdf, research paper4.pdf, research paper1.pdf | **Latency:** 20.32s | **In tok:** 1278
**Judge:** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate's answer does not address the question about the training supervision signals in paper 1 and paper 6, and instead provides unrelated information about fine-tuning and instruction fine-tuning._

**research paper3.pdf:**
* Fine-tuning the embedding model on a domain-specific dataset is essential to mitigate discrepancies in proprietary jargon [1].

**research paper4.pdf:**
* The models in paper 4 are instruction finetuned, with the task specification and/or instruction placed at the beginning of the input context, which may lead to a bias towards the start of the input context [4].
* The performance of instruction finetuned models (MPT-30B-Instruct) is similar to their base models (MPT-30B), with a U-shaped performance curve where performance is highest when relevant information occurs at the start or end of the input context [4].

**research paper1.pdf:**
• FEVER is a retrieval problem coupled with an entailment reasoning task, requiring classification of natural language claims as supported, refuted, or unverifiable from Wikipedia [5].

## Q128 [ambiguous | ambiguous]
**Question:** Is this the same as other AI?
**Badge:** `clarification_needed` | **Cited:** (none) | **Latency:** 0.00s | **In tok:** 1117
**Judge:** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly asked for clarification instead of providing an ambiguous answer._

Which specific AI system or uploaded document would you like to compare against? Please name it explicitly so I can check the uploaded documents for evidence.
