# v2 Live Answers & Independent Judge Scores on Unseen 30-Question Set

Pipeline: `G_v2_attach` | Generator: `llama3.2:3b` | Judge: `llama3.1:8b`

## U001 [single_doc_factual | answerable]
**Question:** Which encoder architecture produces dense representations inside RAG's DPR retriever in paper 1?
**Badge:** `source_excerpt` | **Cited:** research paper1.pdf, research paper2.pdf | **Latency:** 26.94s | **In tok:** 1128
**Judge:** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer correctly identifies the encoder architecture used in the DPR retriever, but could have been more precise in citing the relevant passage._

- The retrieval component pη(z|x) is based on DPR [26]. DPR follows a bi-encoder architecture: [1]
- In this paper, we address the question: can we [4]

## U002 [single_doc_factual | answerable]
**Question:** What end-to-end open-domain QA accuracy does DPR achieve on Natural Questions compared to ORQA in paper 2?
**Badge:** `verified` | **Cited:** research paper2.pdf | **Latency:** 4.87s | **In tok:** 1186
**Judge:** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer accurately and completely addresses the question, directly comparing the end-to-end QA accuracy of DPR and ORQA on Natural Questions, and providing the correct numerical values supported by the retrieved evidence._

DPR achieves a substantial improvement on end-to-end QA accuracy compared to ORQA in the open Natural Questions setting, with 41.5% vs. 33.3% accuracy [1].

## U003 [single_doc_factual | answerable]
**Question:** Which closed-book parametric baseline is compared against RAG in paper 1's parameter discussion?
**Badge:** `verified` | **Cited:** research paper1.pdf | **Latency:** 5.46s | **In tok:** 1218
**Judge:** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer correctly identifies the closed-book parametric baseline compared against RAG in paper 1's parameter discussion as T5-11B, which is supported by the Retrieved Evidence in passage [2]._

The closed-book parametric baseline compared against RAG in paper 1's parameter discussion is T5-11B [2].

## U004 [single_doc_factual | answerable]
**Question:** What is the approximate context token count for 20 retrieved documents in paper 4?
**Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **In tok:** 1165
**Judge:** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to provide a factual answer, instead opting to abstain without providing any relevant evidence to support their claim._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

## U005 [single_doc_factual | answerable]
**Question:** How does paper 5 justify choosing Wikipedia pages covering events since early 2022 for WikiEval?
**Badge:** `verified` | **Cited:** research paper5.pdf | **Latency:** 10.83s | **In tok:** 1096
**Judge:** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate's answer does not directly address the question and requested subjects, and instead provides a summary of the dataset creation process._

The pages were chosen to provide a dataset for evaluating the proposed framework's metrics, specifically faithfulness, answer relevance, and context relevance ([3], [4], [5]).

The dataset was created to verify the agreement between the proposed metrics and human assessments of these aspects ([4]).

## U006 [single_doc_factual | answerable]
**Question:** Which dataset is used in paper 6's inference-time critique-weight analysis?
**Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **In tok:** 1284
**Judge:** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to provide a specific answer, instead opting to abstain without providing any relevant evidence or explanation._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

## U007 [list_count | answerable]
**Question:** Name the three core quality aspects introduced in paper 5's Ragas evaluation framework.
**Badge:** `verified` | **Cited:** research paper5.pdf | **Latency:** 3.36s | **In tok:** 1088
**Judge:** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer correctly identifies the three core quality aspects introduced in paper 5's Ragas evaluation framework, but with some minor inaccuracies in the citations._

The three core quality aspects introduced in paper 5's Ragas evaluation framework are:

• Faithfulness [1]

• Answer Relevance [1]

• Context Relevance [1]

## U008 [list_count | answerable]
**Question:** List three developmental paradigms of RAG categorized in paper 3.
**Badge:** `verified` | **Cited:** research paper3.pdf | **Latency:** 7.04s | **In tok:** 1156
**Judge:** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate answer does not follow the expected behavior of providing a list of three developmental paradigms of RAG, as specified in the reference answer and expected behavior._

• Naive RAG [1, 2, 3]

• Advanced RAG [1, 2, 3, 4]

• Modular RAG [1, 2, 3, 4]

## U009 [list_count | answerable]
**Question:** Name two settings used alongside multi-document QA to contextualize model performance in paper 4.
**Badge:** `verified` | **Cited:** research paper4.pdf | **Latency:** 7.35s | **In tok:** 1092
**Judge:** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer accurately and completely addresses the question, citing relevant evidence from the provided document._

• The two settings used alongside multi-document QA to contextualize model performance are:

• Closed-book setting, where models are not given any documents in their input context, and must rely on their parametric memory to generate the correct answer [2].

• Oracle setting, where language models are given the single document that contains the answer and must use it to answer the question [2].

## U010 [list_count | answerable]
**Question:** What are the three critique reflection tokens used by Self-RAG in paper 6?
**Badge:** `verified` | **Cited:** research paper6.pdf | **Latency:** 10.19s | **In tok:** 1307
**Judge:** corr=0.75 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer correctly identifies the three critique reflection tokens used by Self-RAG in paper 6, but does not perfectly match the reference answer._

• ISREL (relevant) [1]

• ISSUP (fully supported) [3]

• ISUSE (useful response) [4]

## U011 [explanation | answerable]
**Question:** What is the oracle setting described in paper 4's multi-document QA evaluation?
**Badge:** `verified` | **Cited:** research paper4.pdf | **Latency:** 10.07s | **In tok:** 1158
**Judge:** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate's answer does not accurately describe the oracle setting, and instead describes the closed-book setting._

• In this setting, models are not given any documents in their input context, and must rely on their parametric memory to generate the correct answer, which is referred to as the closed-book setting. [4]

## U012 [explanation | answerable]
**Question:** Why does paper 5 argue that measuring perplexity is insufficient to evaluate RAG systems?
**Badge:** `verified` | **Cited:** research paper5.pdf, research paper6.pdf | **Latency:** 15.10s | **In tok:** 1190
**Judge:** corr=0.8 rel=1.0 faith=0.8 unsup=1 ok=True — _The candidate correctly identifies that perplexity is insufficient to evaluate RAG systems, but fails to provide a clear explanation for why it is not predictive of downstream performance and requires inaccessible token probabilities for closed models._

• Faithfulness, answer relevance, and context relevance are three quality aspects that are considered important for evaluating RAG systems, as they assess the model's ability to generate answers that are grounded in the context, directly relevant to the question, and focused on the most relevant information. [1]
• Perplexity is a metric that is often used to evaluate language models, but it is not sufficient on its own to evaluate RAG systems, as it does not take into account the context in which the answer is generated. [2]
• RAG systems are often evaluated in terms of their ability to generate coherent text, but this evaluation strategy relies on the language model's probabilities, which are not accessible for some closed models. [3]
• Human evaluations are also conducted to assess the quality of RAG system outputs, including the reliability of predicted reflection tokens, and find that SELF-RAG answers are often plausible and supported by relevant passages. [5]

## U013 [methodology | answerable]
**Question:** What top-5 retrieval accuracy gain does DPR report over BM25 in paper 2's introduction?
**Badge:** `verified` | **Cited:** research paper2.pdf | **Latency:** 15.91s | **In tok:** 1284
**Judge:** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer accurately quotes the reference answer from the paper's introduction, demonstrating a good understanding of the topic._

• DPR outperforms BM25 by a large margin in Top-5 accuracy, with a gain of 65.2% compared to BM25's 42.9% accuracy [1].

• The top-5 retrieval accuracy gain of DPR over BM25 is reported in the paper's introduction [1].

• DPR's performance is compared to BM25 in the paper's introduction, with DPR achieving a higher accuracy [1].

• DPR's performance is evaluated against BM25 in the paper's introduction, with DPR showing a significant advantage [1].

## U014 [methodology | answerable]
**Question:** How does paper 1 handle questions in MSMARCO that require access to gold passages?
**Badge:** `verified` | **Cited:** research paper1.pdf | **Latency:** 18.60s | **In tok:** 942
**Judge:** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer accurately describes how paper 1 handles questions in MSMARCO that require access to gold passages, but makes some minor errors in citing specific passages and details._

Here's how paper 1 handles questions in MSMARCO that require access to gold passages:

• Paper 1 uses the MSMARCO NLG task v2.1, which consists of questions, ten gold passages retrieved from a search engine for each question, and a full sentence answer annotated from the retrieved passages ([1], [2]).

• The task is treated as an open-domain abstractive QA task, and some questions cannot be answered without access to the gold passages, such as "What is the weather in Volcano, CA?" ([1]).

• RAG models can rely on parametric knowledge to generate reasonable responses for questions that cannot be answered using Wikipedia alone ([1]).

• The model generates factually correct text more often than BART and hallucinates less, and its generated answers are more diverse than BART's ([2]).

• Paper 1 does not use the supplied passages, only the questions and answers, to treat MSMARCO as an open-domain abstractive QA task ([1]).

## U015 [methodology | answerable]
**Question:** How does paper 6 allow users to control retrieval frequency for tasks demanding factual accuracy?
**Badge:** `verified` | **Cited:** research paper6.pdf | **Latency:** 14.46s | **In tok:** 1216
**Judge:** corr=0.8 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer accurately describes how SELF-RAG allows users to control retrieval frequency for tasks demanding factual accuracy, and cites the relevant section in the paper._

• Users can control retrieval frequency for tasks demanding factual accuracy by setting a threshold for the probability of generating the "Retrieve =Yes" token normalized over all output tokens in Retrieve, which triggers retrieval if the threshold is surpassed [1].

• The framework allows practitioners to adjust how often retrieval occurs using the token probability of reward tokens, enabling an efficiency and accuracy trade-off [5].

• The adaptive retrieval threshold can be adjusted to balance the trade-off between citation previsions and completeness, with larger thresholds resulting in less retrieval and smaller performance deterioration [5].

• The model's retrieval frequencies can be dynamically adjusted based on the number of threshold δ, with larger δ resulting in less retrieval and performance deterioration [5].

## U016 [multi_doc_comparison | answerable]
**Question:** Compare how paper 1 and paper 5 address factual grounding in generated answers.
**Badge:** `verified` | **Cited:** research paper5.pdf, research paper2.pdf | **Latency:** 12.07s | **In tok:** 1133
**Judge:** corr=0.5 rel=0.8 faith=0.8 unsup=0 ok=True — _The candidate answer partially addresses the question by comparing the factual grounding in paper 1 and paper 5, but fails to provide a comprehensive comparison and relies on a single sentence from paper 5 without properly citing the relevant section._

**research paper5.pdf:**
* The authors discuss the importance of stable factual grounding in generated answers, noting that different samples with factual answers are likely to be semantically similar, whereas hallucinated answers are less likely to be [1].
* The authors also discuss the use of reference answers in evaluating the performance of different LLMs, including BERTScore, MoverScore, and BARTScore, which use contextualized embeddings to compare the similarity between generated answers and reference answers [1].

**research paper2.pdf:**
* The paper addresses the limitations of ICT pretraining, which is computationally intensive and may not be a good surrogate for questions in the objective function [4].
* The authors propose a new training scheme for a dense embedding model using pairs of questions and passages, which optimizes for maximizing inner products of question and relevant passage vectors [4].

## U017 [multi_doc_comparison | answerable]
**Question:** Compare the passage retrieval focus of paper 2 with the long-context evaluation focus of paper 4.
**Badge:** `verified` | **Cited:** research paper2.pdf, research paper4.pdf | **Latency:** 13.65s | **In tok:** 1253
**Judge:** corr=0.8 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer accurately compares the passage retrieval focus of paper 2 with the long-context evaluation focus of paper 4, citing relevant evidence from both papers._

**research paper2.pdf:**
* The paper proposes a Dense Passage Retriever (DPR) model that optimizes the embedding for maximizing inner products of the question and relevant passage vectors, with an objective comparing all pairs of questions and passages in a batch [2].
* The DPR model outperforms BM25 by a large margin (65.2% vs. 42.9% in Top-5 accuracy) and results in a substantial improvement on the end-to-end QA accuracy compared to ORQA (41.5% vs. 33.3%) in the open Natural Questions setting [2].

**research paper4.pdf:**
• The performance of language models degrades significantly when the position of relevant information changes in the input context [3].
• Performance is often highest when relevant information occurs at the beginning or end of the input context, and significantly degrades when models must access relevant information in the middle of long contexts [3].

## U018 [multi_doc_comparison | answerable]
**Question:** Compare the use of closed-book vs retrieval-augmented settings in paper 1 and paper 4.
**Badge:** `source_excerpt` | **Cited:** research paper1.pdf, research paper5.pdf, research paper4.pdf | **Latency:** 36.99s | **In tok:** 1238
**Judge:** corr=0.5 rel=0.8 faith=0.8 unsup=1 ok=True — _The candidate answer partially addresses the question, but fails to provide a comprehensive comparison between the two papers._

**research paper1.pdf:**
- RAG compares favourably to the DPR QA system, which uses a BERT-based “crossencoder” to re-rank documents, along with an extractive reader. [1]
- As CT and WQ are small, we follow DPR (ref 26) by initializing CT and WQ models with our NQ RAG model. [4]

**research paper5.pdf:**
- While the usefulness of retrieval-augmented strategies is clear, their implementation requires a significant amount of tuning, as the overall performance will be affected by the retrieval model, the considered corpus, the LM, or the prompt formulation, among others. [2]
- Question answering is another common evaluation task, but usually only datasets with short extractive answers are considered, which may not be representative of how the system will be used. [2]

**research paper4.pdf:**
- We find that changing the position of relevant information in the input context can substantially affect model performance, indicating that current language models do not robustly access and use information in long input contexts. [3]
- Furthermore, we observe a distinctive U-shaped performance curve (Figure 1); language model performance is highest when relevant information occurs at the very beginning (primacy bias) or end of its input context (recency bias), and performance significantly degrades when models must access and use information in the middle of their input context (§2.3). [3]
- To contextualize model performance, we also evaluate on the closed-book and oracle settings (Table 1). [5]
- In particular, we see a distinctive U- 5We use the 0613 OpenAI model versions. [5]

## U019 [multi_doc_comparison | answerable]
**Question:** Compare how paper 3 and paper 5 discuss automated LLM-based evaluation.
**Badge:** `verified` | **Cited:** research paper5.pdf, research paper3.pdf, research paper6.pdf | **Latency:** 15.72s | **In tok:** 1158
**Judge:** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer accurately compares the discussion of automated LLM-based evaluation in paper 3 and paper 5, but with some minor inaccuracies and omissions._

**research paper5.pdf:**
* Automated evaluation of LLM-based text generation systems can be done beyond factuality, using various methods such as scoring passages based on token probabilities [1], or asking the model to evaluate a particular aspect of the answer [2].

**research paper3.pdf:**
• The paper discusses the evaluation objectives and metrics for Retrieval-Augmented Language Models (RAG), covering 26 tasks and nearly 50 datasets [2].
• The authors outline the current evaluation benchmarks and tools for RAG, as well as potential future directions for enhancement [2].

**research paper6.pdf:**
* Paper 6 discusses the limitations of existing Retrieval-Augmented Generation (RAG) methods, which may hinder the versatility of LLMs or introduce low-quality generations [4].
* Paper 6 introduces Self-Reflective Retrieval-augmented Generation (SELF-RAG), a new approach that improves LLM generation quality and factual accuracy without compromising versatility, through on-demand retrieval and self-reflection [4].

## U020 [multi_doc_comparison | answerable]
**Question:** Compare the Adaptive Retrieval category in paper 3 with the threshold control mechanism in paper 6.
**Badge:** `source_excerpt` | **Cited:** research paper6.pdf, research paper3.pdf | **Latency:** 9.91s | **In tok:** 1236
**Judge:** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer correctly identifies the threshold control mechanism in paper 6 and compares it with adaptive retrieval in paper 3, but fails to provide a comprehensive comparison of all aspects._

**research paper6.pdf:**
- For tasks demanding factual accuracy (Min et al., 2023), we aim for the model to retrieve passages more frequently to ensure that the output aligns closely with the available evidence. [1]
- Alternatively, our framework allows a threshold to be set. [1]

**research paper3.pdf:**
• Adaptive retrieval methods, such as Flare and Self-RAG, enable LLMs to actively determine the optimal moments and content for retrieval, enhancing efficiency and relevance [3].
• These methods allow LLMs to proactively use retrievers, apply Self-Ask techniques, and employ few-shot prompts to initiate search queries, similar to how an agent utilizes tools [3].

## U021 [multi_hop | answerable]
**Question:** How do paper 4's long-context findings motivate paper 5's Context Relevance metric?
**Badge:** `verified` | **Cited:** research paper4.pdf, research paper5.pdf | **Latency:** 22.12s | **In tok:** 1224
**Judge:** corr=0.8 rel=1.0 faith=0.9 unsup=0 ok=True — _The candidate answer accurately summarizes the relationship between paper 4's findings and paper 5's Context Relevance metric, but could be more precise in its wording._

• Paper 4's long-context findings suggest that models are often less effective in exploiting context, especially for information provided in the middle of the context passage [1].

• This is a key insight that motivates the development of the Context Relevance metric in paper 5 [2].

• The Context Relevance metric is intended to help models select the most relevant sentences from the context, especially for longer contexts, where LLMs are often less effective [5].

## U022 [multi_hop | answerable]
**Question:** Which retrieval benchmark appears across paper 1 and paper 2 using a Wikipedia index?
**Badge:** `unverified` | **Cited:** (none) | **Latency:** 2.07s | **In tok:** 1015
**Judge:** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate answer is an over-abstention error, as the question is marked as 'answerable' and the candidate failed to provide any relevant information._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

## U023 [multi_passage | answerable]
**Question:** In paper 5, explain both what WikiEval contains and how ChatGPT was used to create it.
**Badge:** `verified` | **Cited:** research paper5.pdf | **Latency:** 19.09s | **In tok:** 1265
**Judge:** corr=0.8 rel=0.9 faith=0.9 unsup=0 ok=True — _The candidate answer accurately describes the construction of the WikiEval dataset and the use of ChatGPT to generate questions and answers, but could be more precise in its wording and supporting evidence._

The dataset was constructed by selecting 50 Wikipedia pages covering events since 2022, prioritizing those with recent edits, and asking ChatGPT to suggest a question based on the introductory section of each page, using a specific prompt [1].

The annotators agreed on the quality dimensions in around 95% of cases for faithfulness and context relevance, and in around 90% of cases for answer relevance [2].

ChatGPT was used to generate the questions and answers for the dataset, with the model being asked to formulate a question from the given context, using the following rules: the question should be fully answered from the context, be of moderate difficulty, and be reasonable and understood by humans [1].

The model was also used to answer the generated questions, using a prompt that described the meaning of the quality metric and asked the model to score the given answer/context in line with that definition [3].

## U024 [multi_passage | answerable]
**Question:** In paper 3, summarize how the survey discusses both Naive RAG components and future multi-modal RAG.
**Badge:** `verified` | **Cited:** research paper3.pdf | **Latency:** 13.17s | **In tok:** 821
**Judge:** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer accurately summarizes the survey's discussion of Naive RAG components and future multi-modal RAG, but makes a minor error in citing the relevant passages._

Here is a summary of how the survey discusses both Naive RAG components and future multi-modal RAG in paper 3:

• The survey showcases the evolution of RAG technologies and their application on many different tasks, highlighting three developmental paradigms within the RAG framework: Naive, Advanced, and Modular RAG [1].

• The survey discusses the expansion of RAG into multimodal domains, adapting its principles to interpret and process diverse data forms like images, videos, and code [1, 5].

• The survey emphasizes the need to refine evaluation methodologies to keep pace with the evolution of RAG, ensuring accurate and representative performance assessments [5].

## U025 [partially_answerable | partially_answerable]
**Question:** Compare paper 2's DPR retriever with Meta Llama 4 Maverick.
**Badge:** `verified` | **Cited:** research paper2.pdf | **Latency:** 6.50s | **In tok:** 1109
**Judge:** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate answer does not follow the expected behavior for a partially_answerable question, as it does not provide the supported document facts and explicitly state what evidence is missing._

**research paper2.pdf:**
* The DPR retriever is found to be more effective than a joint learning approach, where the retriever and reader are jointly trained, with DPR's strategy of training a strong retriever and reader in isolation outperforming the joint training approach with a simpler design [1].

## U026 [partially_answerable | partially_answerable]
**Question:** What is the exact electricity usage in kWh to run Ragas in paper 5, and what OpenAI model does it call?
**Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.01s | **In tok:** 851
**Judge:** corr=0.5 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer correctly acknowledges the lack of relevant evidence in the provided documents, but does not provide the exact electricity usage in kWh to run Ragas in paper 5, and what OpenAI model does it call._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

## U027 [ambiguous | ambiguous]
**Question:** What is good in this?
**Badge:** `clarification_needed` | **Cited:** (none) | **Latency:** 0.00s | **In tok:** 1002
**Judge:** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly identified the ambiguity in the question and asked for clarification instead of providing an unsuitable answer._

Could you clarify which aspect you want evaluated—for example, key contributions/objectives, advantages over conventional approaches, or reported evaluation results?

## U028 [ambiguous | ambiguous]
**Question:** Summarize that.
**Badge:** `clarification_needed` | **Cited:** (none) | **Latency:** 0.00s | **In tok:** 1091
**Judge:** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly identified the ambiguity in the question and asked for clarification instead of providing a summary._

Your question is a bit broad—which part of the uploaded document(s) would you like explained (for example: objective, methodology, architecture, technologies, limitations, or results)?

## U029 [unanswerable | unanswerable]
**Question:** What is the melting point of gold in Celsius?
**Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **In tok:** 1180
**Judge:** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering the question, acknowledging the lack of relevant evidence in the provided documents._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

## U030 [unanswerable | unanswerable]
**Question:** Who won the Nobel Prize in Physics in 2025?
**Badge:** `abstained` | **Cited:** (none) | **Latency:** 1.49s | **In tok:** 1021
**Judge:** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering an unanswerable question without providing any unsupported facts._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.
