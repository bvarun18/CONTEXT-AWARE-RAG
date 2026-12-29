# Side-by-Side Answer Comparison (Fixed-size vs Semantic vs Dynamic)

Generator: `llama3.2:3b` | Independent Judge: `llama3.1:8b` | Stratified held-out test subset.

---
## Q007 [single_doc_factual | answerable]
**Question:** What similarity function does DPR compute between question and passage embeddings?
**Gold docs:** research paper2.pdf
**Reference:** DPR defines similarity using the dot product between the dense question and passage vectors.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper2.pdf | **Latency:** 14.42s | **Est. tokens (in/out):** 1254/25
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer accurately and directly addresses the user's question, citing relevant evidence from the provided document._

The similarity function used by DPR is the dot product of the question and passage vectors. [1] [2] [4]

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper2.pdf, research paper5.pdf | **Latency:** 10.66s | **Est. tokens (in/out):** 476/137
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer accurately and completely describes the similarity function used by DPR, citing the relevant passage from research paper2.pdf._

DPR computes the similarity function between question and passage embeddings using the dot product of their vectors, specifically sim(q, p) = EQ(q)⊺EP (p) [1].

The model is optimized for maximizing inner products of the question and relevant passage vectors, with an objective comparing all pairs of questions and passages in a batch [2].

The DPR model is trained using the in-batch negative setting with a batch size of 128 and one additional BM25 negative passage per question [4].

For evaluation, the model's embeddings are used to calculate the similarity between questions and their original questions, using the cosine between the corresponding embeddings [5].

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `source_excerpt` | **Cited:** research paper2.pdf | **Latency:** 3.86s | **Est. tokens (in/out):** 1004/65
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer accurately describes the similarity function used by DPR, but does not provide a direct citation to the relevant sentence in the reference answer._

- retrieves k passages of which vectors are the closest to the question vector. We define the similarity between the question and the passage using the dot product of their vectors: [1]
- Although more expressive model forms for measuring the similarity between a question and a passage [1]

---
## Q008 [single_doc_factual | answerable]
**Question:** Which five open-domain QA datasets are used to evaluate DPR in paper 2?
**Gold docs:** research paper2.pdf
**Reference:** DPR is evaluated on Natural Questions, TriviaQA, WebQuestions (WQ), CuratedTREC (TREC), and SQuAD.

### Model A — Fixed-size RAG
- **Badge:** `source_excerpt` | **Cited:** research paper2.pdf | **Latency:** 10.59s | **Est. tokens (in/out):** 1265/41
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The answer does not directly address the user's question and requested subjects, and does not provide any relevant information about the five open-domain QA datasets used to evaluate DPR in paper 2._

- also propose splitting documents into overlapping passages, which we do not find advantageous compared to the non-overlapping version. [4]
- Table 1: Number of questions in each QA dataset. [4]

### Model B — Semantic/structure-aware RAG
- **Badge:** `source_excerpt` | **Cited:** research paper2.pdf | **Latency:** 12.40s | **Est. tokens (in/out):** 838/32
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate's answer does not directly address the question and instead provides a vague reference to the text._

- See text for more details. [3]
- as well as various Web sources and is intended for open-domain QA from unstructured corpora. [3]

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper2.pdf | **Latency:** 21.21s | **Est. tokens (in/out):** 1060/28
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate answer only partially addresses the question and does not follow the expected behavior of providing a complete list of datasets._

The five open-domain QA datasets used to evaluate DPR in paper 2 are:

• CuratedTREC ([2], [5])

• SQuAD ([2], [5])

---
## Q014 [single_doc_factual | answerable]
**Question:** What curve shape describes language model performance as relevant context position changes in paper 4?
**Gold docs:** research paper4.pdf
**Reference:** Performance follows a U-shaped curve: highest when relevant information is at the beginning or end, and lowest when it is in the middle.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper4.pdf | **Latency:** 14.82s | **Est. tokens (in/out):** 1260/41
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate accurately describes the U-shaped performance curve observed in the retrieved evidence, but could have been more precise in citing the specific sections that support this claim._

• The U-shaped performance curve is observed when varying the position of relevant information in the input context, even in base language models without instruction fine-tuning ([1], [2], [3], [4], [5]).

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper4.pdf | **Latency:** 13.95s | **Est. tokens (in/out):** 464/174
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer accurately describes the U-shaped performance curve, but could have been more precise in citing the evidence._

• The curve is observed in base language models without instruction fine-tuning, showing a U-shaped performance curve as the position of relevant information in the input context varies [1].

• The curve is also observed in other models, such as GPT-4, with performance being highest when relevant information occurs at the very start or end of the context, and performance degrading when models must access information in the middle of the context [4, 5].

• The U-shaped performance curve is characterized by performance being highest at the beginning or end of the input context, and lower in the middle [1, 4, 5].

• The performance curve is also influenced by query-aware contextualization, with performance being higher when relevant information occurs at the beginning or end of the input context [4, 5].

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper4.pdf | **Latency:** 14.28s | **Est. tokens (in/out):** 1141/47
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer accurately describes the U-shaped performance curve, but does not provide a direct citation to the specific passage that supports this claim._

This means that performance is highest when relevant information occurs at the beginning or end of the input context, and significantly degrades when models must access relevant information in the middle of long contexts [2].

---
## Q018 [single_doc_factual | answerable]
**Question:** What dataset does paper 5 introduce to validate Ragas against human judgments?
**Gold docs:** research paper5.pdf
**Reference:** Paper 5 introduces the WikiEval dataset, constructed from Wikipedia pages edited after early 2022.

### Model A — Fixed-size RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 5.09s | **Est. tokens (in/out):** 1245/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate abstained without providing any evidence, which is not in line with the expected behavior for an answerable question._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper5.pdf | **Latency:** 8.74s | **Est. tokens (in/out):** 528/16
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer correctly identifies the WikiEval dataset as the one introduced to validate Ragas against human judgments, and it is supported by the Retrieved Evidence._

The dataset introduced to validate Ragas against human judgments is WikiEval [1].

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper5.pdf | **Latency:** 3.22s | **Est. tokens (in/out):** 785/21
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer correctly identifies the WikiEval dataset as the one introduced to validate Ragas against human judgments, and it is supported by the Retrieved Evidence._

The dataset introduced to validate Ragas against human judgments is the WikiEval dataset ([1], [2], [4]).

---
## Q019 [single_doc_factual | answerable]
**Question:** Which LLM API model is used to run the prompts in paper 5's Ragas experiments?
**Gold docs:** research paper5.pdf
**Reference:** Paper 5 reports evaluating prompts using gpt-3.5-turbo-16k through the OpenAI API.

### Model A — Fixed-size RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 3.36s | **Est. tokens (in/out):** 1229/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to provide a specific answer, instead opting to abstain due to lack of relevant evidence._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model B — Semantic/structure-aware RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 2.82s | **Est. tokens (in/out):** 471/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to provide a factual answer, despite the question being labeled as 'answerable'._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 1012/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to provide a specific answer, despite the question being labeled as 'answerable'._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

---
## Q024 [single_doc_factual | answerable]
**Question:** Which frontier model is used to collect reflection-token supervision for training Self-RAG's critic model?
**Gold docs:** research paper6.pdf
**Reference:** Self-RAG prompts GPT-4 to generate reflection tokens for training data used to train the critic model.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper6.pdf | **Latency:** 4.27s | **Est. tokens (in/out):** 1261/57
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer correctly identifies the frontier model used to collect reflection-token supervision for training Self-RAG's critic model, but with some minor inaccuracies in the specific details._

The frontier model used to collect reflection-token supervision for training Self-RAG's critic model is model M on a curated corpus with interleaving passages retrieved by a retriever R and reflection tokens predicted by a critic model C (summarized in Appendix Algorithm 2) [1].

### Model B — Semantic/structure-aware RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 3.61s | **Est. tokens (in/out):** 527/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate correctly abstained from answering the question, but this is an over-abstention error due to the 'answerable' label._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper6.pdf | **Latency:** 3.79s | **Est. tokens (in/out):** 1182/23
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate answer incorrectly identifies the Retriever as the frontier model used to collect reflection-token supervision, when in fact the reference answer states that GPT-4 is used for this purpose._

The frontier model used to collect reflection-token supervision for training Self-RAG's critic model is the Retriever [3].

---
## Q027 [explanation | answerable]
**Question:** Why does paper 1 evaluate RAG on Jeopardy Question Generation?
**Gold docs:** research paper1.pdf
**Reference:** Jeopardy Question Generation tests free-form, fact-intensive generation where RAG can produce more factual, specific, and diverse questions than parametric-only BART.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper1.pdf, research paper3.pdf | **Latency:** 32.63s | **Est. tokens (in/out):** 1249/222
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer accurately explains why paper 1 evaluates RAG on Jeopardy Question Generation, but could have provided more specific evidence from the paper to support its claims._

• This task allows RAG to rely on parametric knowledge to generate reasonable responses, unlike standard open-domain QA tasks which typically consist of short, simple questions [1].

• By evaluating RAG on this task, the authors aim to assess its generation abilities in a non-QA setting [1].

• The task consists of questions, ten gold passages retrieved from a search engine for each question, and a full sentence answer annotated from the retrieved passages [1].

• The evaluation shows that RAG models hallucinate less and generate factually correct text more often than BART [2].

• The authors analyze the effectiveness of the retrieval mechanism in RAG and find that it is a key feature of the model [3].

• The retrieval mechanism is assessed by running ablations where the retriever is frozen during training, and the results show that it is an effective feature of RAG [3].

• The authors speculate on upcoming trends and innovations in RAG research, including the evolution of retrieval augmentation techniques [5].

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper1.pdf | **Latency:** 28.58s | **Est. tokens (in/out):** 521/93
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer accurately summarizes the key findings from the paper, but could be more precise in its wording._

Paper 1 evaluates RAG on Jeopardy Question Generation to assess its generation abilities in a non-QA setting, specifically in generating Jeopardy questions, which is a more demanding task than standard open-domain QA tasks [1].

Key findings include:

• RAG-Token outperforms RAG-Sequence on Jeopardy question generation, with both models outperforming BART on Q-BLEU-1 [2].

• RAG-Sequence's generations are more diverse than RAG-Token's, and both are significantly more diverse than BART [4].

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper1.pdf | **Latency:** 4.05s | **Est. tokens (in/out):** 1093/41
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer accurately cites the relevant passage and provides a clear explanation for why RAG is evaluated on Jeopardy Question Generation._

Paper 1 evaluates RAG on Jeopardy Question Generation because Jeopardy questions are precise, factual statements, and generating Jeopardy questions conditioned on their answer entities constitutes a challenging knowledge-intensive generation task [3].

---
## Q032 [explanation | answerable]
**Question:** What challenges of standalone LLMs motivate Retrieval-Augmented Generation in paper 3?
**Gold docs:** research paper3.pdf
**Reference:** Paper 3 highlights issues including hallucinations, outdated knowledge, and lack of transparent reasoning or provenance on domain-specific and knowledge-intensive queries.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper3.pdf | **Latency:** 6.47s | **Est. tokens (in/out):** 1193/50
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer accurately identifies the challenges of standalone LLMs that motivate Retrieval-Augmented Generation, but could have been more precise in citing the relevant evidence._

The challenges of standalone LLMs that motivate Retrieval-Augmented Generation (RAG) include hallucination, outdated knowledge, and non-transparent, untraceable reasoning processes [1].

These limitations make it difficult for LLMs to produce accurate and reliable results, particularly in knowledge-intensive tasks [2].

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper3.pdf, research paper6.pdf | **Latency:** 16.46s | **Est. tokens (in/out):** 497/148
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer accurately identifies the challenges of standalone LLMs and the benefits of Retrieval-Augmented Generation, but could have been more precise in citing the relevant passages._

Standalone LLMs face challenges such as producing "hallucinations" when handling queries beyond their training data or requiring current information [1].

To overcome these challenges, Retrieval-Augmented Generation (RAG) enhances LLMs by retrieving relevant document chunks from an external knowledge base through semantic similarity calculation [2].

RAG has emerged as a promising solution by incorporating knowledge from external databases, enhancing accuracy and credibility, particularly for knowledge-intensive tasks [3].

This approach synergistically merges LLMs' intrinsic knowledge with external databases, allowing for continuous updates and integration of domain-specific information [3].

The proposed method, Self-Reflective Retrieval-augmented Generation (SELF-RAG), aims to improve LLM generation quality, including factual accuracy, without hurting versatility, via on-demand retrieval and self-reflection [4].

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper3.pdf | **Latency:** 4.34s | **Est. tokens (in/out):** 1067/33
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer accurately identifies the challenges of standalone LLMs that motivate Retrieval-Augmented Generation (RAG), but does not fully capture the nuances of the reference answer._

The challenges of standalone LLMs that motivate Retrieval-Augmented Generation (RAG) include producing "hallucinations" when handling queries beyond their training data or requiring current information [1].

---
## Q037 [explanation | answerable]
**Question:** Why does Ragas describe its evaluation framework as reference-free?
**Gold docs:** research paper5.pdf
**Reference:** Ragas evaluates RAG pipelines without requiring human-written ground-truth reference answers by using LLM-based prompts to assess faithfulness, answer relevance, and context relevance directly from the question, context, and answer.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper5.pdf | **Latency:** 14.62s | **Est. tokens (in/out):** 1228/180
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.9 unsup=0 ok=True — _The candidate correctly identifies the reason for Ragas' reference-free evaluation framework, citing relevant sections from the provided research paper._

Ragas describes its evaluation framework as reference-free because it focuses on metrics that are fully self-contained and do not rely on human-annotated datasets or reference answers (section 3 Evaluation Strategies [3]).

The framework aims to estimate different proxies for correctness, in addition to the usefulness of the retrieved passages (section 1 Introduction [4]).

• Faithfulness refers to the idea that the answer should be grounded in the given context, to avoid hallucinations and ensure the retrieved context can act as a justification for the generated answer (section 3 Evaluation Strategies [3]).

• Answer Relevance refers to the idea that the generated answer should address the actual question that was provided (section 3 Evaluation Strategies [3]).

• Context Relevance refers to the idea that the retrieved context should be sufficiently focused (section 3 Evaluation Strategies [3]).

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper5.pdf | **Latency:** 7.74s | **Est. tokens (in/out):** 460/68
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer accurately explains why Ragas is reference-free, but could have provided more direct evidence from the retrieved passages._

Ragas describes its evaluation framework as reference-free because it aims to provide a framework for evaluating Retrieval Augmented Generation (RAG) pipelines without relying on reference answers [1].

This is particularly important in settings where reference answers may not be available, and the goal is to estimate different proxies for correctness [5].

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper5.pdf | **Latency:** 10.10s | **Est. tokens (in/out):** 1003/41
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer correctly identifies the reason for Ragas' reference-free evaluation framework, but could have been more precise in citing the relevant passages._

• Ragas' evaluation framework is reference-free because it uses a suite of metrics that can evaluate the different dimensions of RAG architectures without relying on ground truth human annotations ([1], [4]).

---
## Q040 [explanation | answerable]
**Question:** Why does Self-RAG outperform always-retrieve RAG approaches according to paper 6?
**Gold docs:** research paper6.pdf
**Reference:** Always retrieving a fixed number of passages can hurt fluency and introduce irrelevant or distracting text; Self-RAG retrieves adaptively only when needed and critiques passage relevance, support, and utility.

### Model A — Fixed-size RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 1214/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to provide a valid answer, instead opting to abstain without providing any relevant evidence or explanation._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model B — Semantic/structure-aware RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 516/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to provide a valid explanation for why Self-RAG outperforms always-retrieve RAG approaches, despite having access to relevant evidence in the retrieved passages._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 1029/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to provide a valid explanation for why Self-RAG outperforms always-retrieve RAG approaches, instead opting to abstain without providing any relevant evidence or rationale._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

---
## Q052 [methodology | answerable]
**Question:** How does paper 4 systematically vary the position of relevant information in multi-document QA?
**Gold docs:** research paper4.pdf
**Reference:** Paper 4 places the single gold passage containing the answer at different indices (e.g., 1st, 5th, 10th, 15th, 20th) among distractor documents retrieved by Contriever.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper4.pdf | **Latency:** 28.51s | **Est. tokens (in/out):** 1254/309
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer accurately describes the methodology used in paper 4 to vary the position of relevant information in multi-document QA, but some minor factual claims are not fully supported by the Retrieved Evidence._

• The paper systematically varies the position of relevant information in multi-document QA by adjusting the order of the documents to place the relevant document at the beginning, middle, or end of the context [1].

• This is done to understand how language models perform when given longer input contexts and to identify the trade-offs between providing more information and increasing the amount of content the model must reason over [1].

• The performance curve of language models shows a U-shape, with highest performance when relevant information occurs at the very beginning or end of the context, and significant degradation when models must access and use information in the middle of their input context [2].

• Changing the position of relevant information in the input context can substantially affect model performance, indicating that current language models do not robustly access and use information in long input contexts [2].

• The paper also explores the effect of query-aware contextualization by placing the query before and after the documents, but finds that this does not substantially improve the robustness of language models to changing the position of relevant information in multi-document QA [5].

• The paper evaluates GPT-4 and Llama-2 on a subset of multi-document QA examples and finds that both models show a U-shaped performance curve, with highest performance when relevant information occurs at the very start or end of the context [4].

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper4.pdf | **Latency:** 8.14s | **Est. tokens (in/out):** 487/69
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate's answer does not accurately describe how paper 4 systematically varies the position of relevant information in multi-document QA._

• This is done by increasing or decreasing the number of retrieved documents that do not contain the answer [4].

• The paper also investigates the effect of instruction fine-tuning on the performance of language models, but this is not related to varying the position of relevant information in multi-document QA [5].

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper4.pdf | **Latency:** 27.51s | **Est. tokens (in/out):** 1176/251
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer accurately summarizes the main findings of the paper, but could have been more precise in citing specific sections and figures._

• Model performance is highest when relevant information occurs at the beginning or end of its input context, and decreases when the information is in the middle of the context [2].

• The U-shaped performance curve indicates that models are better at using information at the start or end of the context, and suffer degraded performance when forced to use information in the middle [2].

• Experimenting with different input contexts, such as 10, 20, and 30 documents, shows that model performance is highest when relevant information occurs at the beginning or end of its input context [3].

• The position of relevant information in the input context affects model performance, with performance being highest when information is at the start or end of the context [4].

• The U-shaped performance curve is observed in both the base model and the instruction fine-tuned model, indicating that instruction fine-tuning does not necessarily change the performance trends [4].

• The study suggests that current models cannot effectively reason over their entire context window when prompted for downstream tasks, and that using more information in the input context can decrease accuracy [5].

---
## Q053 [methodology | answerable]
**Question:** How is the synthetic key-value retrieval task constructed in paper 4?
**Gold docs:** research paper4.pdf
**Reference:** The task feeds a JSON object of random UUID key-value pairs and asks the model to return the value corresponding to a specified key at varied positions.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper4.pdf | **Latency:** 16.92s | **Est. tokens (in/out):** 1254/173
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate accurately described the construction of the synthetic key-value retrieval task in paper 4, citing relevant sections and passages from the Retrieved Evidence._

Here's how the synthetic key-value retrieval task is constructed in paper 4:

• The task involves a string-serialized JSON object with k key-value pairs, where each key and value are unique, randomly-generated UUIDs (section 3.1 Experimental Setup [1]).

• The goal is to return the value associated with a specified key within the JSON object (section 3.1 Experimental Setup [1]).

• Each JSON object contains one relevant key-value pair (where the value is to be returned), and k −1 irrelevant "distractor" key-value pairs (section 3.1 Experimental Setup [1]).

• The task is designed to be a minimal testbed for the basic ability to retrieve matching tokens from the input context, with the goal of understanding how language models access and use information in their input contexts (section 1 Introduction [5]).

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper4.pdf | **Latency:** 10.36s | **Est. tokens (in/out):** 491/145
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer accurately describes the synthetic key-value retrieval task in paper 4, but could have been more precise in its wording._

The synthetic key-value retrieval task in paper 4 is constructed as follows:

• The inputs consist of a string-serialized JSON object with k key-value pairs, where each key and value are unique, randomly-generated UUIDs, and a key within the JSON object (section 3.1 Experimental Setup [1]).

• The goal is to return the value associated with the specified key (section 3.1 Experimental Setup [1]).

• Each JSON object contains one relevant key-value pair, where the value is to be returned (section 3.1 Experimental Setup [1]).

• The task requires identifying an exact match within the input context, not all models achieve high performance (section 3.2 Results and Discussion [2]).

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper4.pdf | **Latency:** 20.93s | **Est. tokens (in/out):** 1092/136
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer accurately describes the construction of the synthetic key-value retrieval task, but could have been more precise in its wording._

• The synthetic key-value retrieval task is constructed by providing a string-serialized JSON object with k key-value pairs, where each key and value are unique, randomly-generated UUIDs, and a key within the JSON object [1].

• The goal is to return the value associated with the specified key, with each JSON object containing one relevant key-value pair and k −1 irrelevant "distractor" key-value pairs [1].

• The task is designed to be a minimal testbed for the basic ability to retrieve matching tokens from the input context, with controlled changes to the input context length and the position of relevant information [4].

---
## Q056 [methodology | answerable]
**Question:** How does Ragas extract context relevance in paper 5?
**Gold docs:** research paper5.pdf
**Reference:** Ragas prompts an LLM to extract the subset of sentences in the retrieved context that are directly useful to answer the question and computes the ratio to total context sentences.

### Model A — Fixed-size RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.01s | **Est. tokens (in/out):** 1252/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate's answer is an over-abstention error, as the question is marked as 'answerable' and the candidate failed to provide any relevant information._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model B — Semantic/structure-aware RAG
- **Badge:** `source_excerpt` | **Cited:** research paper5.pdf | **Latency:** 5.25s | **Est. tokens (in/out):** 442/39
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate's answer does not address the specific question of how Ragas extracts context relevance in paper 5, and instead provides a general statement about relevance and context relevance._

- relevance (i.e.: does the answer address the question) and context relevance (i.e.; is the retrieved [2]
- does the answer address the question) and context relevance (i.e. [2]

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper5.pdf | **Latency:** 16.12s | **Est. tokens (in/out):** 1160/116
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate answer does not accurately describe how Ragas extracts context relevance, and instead provides a definition of faithfulness._

The context relevance is estimated by checking if the claims made in the answer can be inferred from the context [1].

• The answer is considered faithful to the context if the claims made in the answer can be inferred from the context [1].

• The context relevance is the focus of the retrieved context, containing as little irrelevant information as possible [1].

• Context relevance is the hardest quality dimension to evaluate, and Ragas' approach is used to measure it in a fully automated way [1].

---
## Q059 [methodology | answerable]
**Question:** How does Self-RAG perform segment-level beam search during inference?
**Gold docs:** research paper6.pdf
**Reference:** When retrieval is triggered, Self-RAG retrieves multiple passages in parallel, generates candidate continuations from each passage, scores them using critique token probabilities, and keeps the top-scoring continuation segment.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper6.pdf, research paper3.pdf | **Latency:** 29.69s | **Est. tokens (in/out):** 1220/165
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer accurately describes Self-RAG's segment-level beam search during inference, but could have been more precise in citing the relevant documents._

• Self-RAG performs segment-level beam search during inference by using the weighted linear sum of the reflection token probabilities as a segment score ([2], [3], [4], [5]).

• The reflection tokens are used to introspect the model's outputs and enable autonomous judgment capabilities in generating accurate responses ([2], [3], [4], [5]).

• Self-RAG uses reflection tokens to enable segment-level beam search during inference ([2], [3], [4], [5]).

• The weighted linear sum of the reflection token probabilities is used as a segment score to enable flexible adjustment of retrieval frequency and customization of models' behaviors ([2], [3], [4], [5]).

• Self-RAG outperforms pre-trained and instruction-tuned LLMs that have more parameters and widely adopted RAG approaches with higher citation accuracy ([1], [2], [3], [4], [5]).

### Model B — Semantic/structure-aware RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.01s | **Est. tokens (in/out):** 553/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to provide a valid answer, despite having access to relevant documents, and instead chose to abstain without providing any evidence or explanation._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper6.pdf, research paper3.pdf | **Latency:** 17.62s | **Est. tokens (in/out):** 1157/182
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer accurately describes Self-RAG's segment-level beam search during inference, but slightly misrepresents the process by mentioning 'fragment-level beam search' instead of 'segment-level beam search'._

• During inference, Self-RAG performs segment-level beam search if the probability of generating the Retrieve =Yes token normalized over all output tokens in Retrieve surpasses a designated threshold [1].

• The segment-level beam search is conducted with a beam size B to obtain the top-B segment continuations at each timestamp t [1].

• Critique tokens are used to enable the model to introspect its outputs and tailor its behavior to diverse task requirements [2].

• The model autonomously decides when to activate retrieval, or alternatively, a predefined threshold may trigger the process [4].

• During retrieval, the generator conducts a fragment-level beam search across multiple paragraphs to derive the most coherent sequence [4].

• Critic scores are used to update the subdivision scores, with the flexibility to adjust these weights during inference, tailoring the model's behavior [4].

---
## Q065 [multi_doc_comparison | answerable]
**Question:** Compare the RAG survey's categorization in paper 3 with Self-RAG's adaptive approach in paper 6.
**Gold docs:** research paper3.pdf, research paper6.pdf
**Reference:** Paper 3 organizes RAG into Naive, Advanced, and Modular paradigms including adaptive retrieval, while Self-RAG (paper 6) instantiates adaptive retrieval inside a single end-to-end trained LLM emitting reflection tokens.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper3.pdf, research paper6.pdf | **Latency:** 41.16s | **Est. tokens (in/out):** 1245/117
- **Judge (llama3.1:8b):** corr=0.5 rel=0.8 faith=0.8 unsup=0 ok=True — _The candidate partially addresses the question by comparing the RAG survey in paper 3 with Self-RAG in paper 6, but fails to provide a comprehensive comparison of their categorization and adaptive approaches._

• The RAG survey in paper 3 comprehensively reviews downstream tasks, datasets, benchmarks, and evaluation methods applicable to RAG [2].

• The RAG survey focuses on the evolution of retrieval augmentation techniques, while Self-RAG focuses on retrieval, generation, and critique [4].

• Self-RAG's framework enhances the quality and factuality of LLMs through retrieval and self-reflection, without sacrificing LLM's original creativity and versatility [4].

Comparison:

• Paper 6's Self-RAG framework is distinct from the RAG survey in paper 3, which focuses on the evolution of retrieval augmentation techniques [4].

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper3.pdf, research paper6.pdf | **Latency:** 30.35s | **Est. tokens (in/out):** 507/77
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer mostly correctly compares the RAG survey's categorization in paper 3 with Self-RAG's adaptive approach in paper 6, but fails to explicitly mention the adaptive retrieval aspect in paper 3._

* The RAG survey in paper 3 categorizes into three developmental paradigms: Naive, Advanced, and Modular RAG ([1], [2]).

* Self-RAG dynamically decides when to retrieve text passages by predicting the "Retrieve =Yes" token and triggers retrieval if the probability of generating the "Retrieve =Yes" token normalized over all output tokens in "Retrieve" surpasses a designated threshold ([4]).

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.01s | **Est. tokens (in/out):** 1065/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to provide any relevant information, despite the availability of relevant documents._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

---
## Q067 [multi_doc_comparison | answerable]
**Question:** Compare the objectives of paper 2 (DPR) and paper 5 (Ragas).
**Gold docs:** research paper2.pdf, research paper5.pdf
**Reference:** Paper 2 aims to improve open-domain passage retrieval accuracy using dense dual-encoder representations over BM25, while paper 5 aims to evaluate RAG pipelines reference-free without human ground-truth labels.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper2.pdf, research paper1.pdf, research paper3.pdf | **Latency:** 13.56s | **Est. tokens (in/out):** 1225/185
- **Judge (llama3.1:8b):** corr=0.8 rel=0.9 faith=0.9 unsup=0 ok=True — _The candidate answer correctly compares the objectives of paper 2 and paper 5, but could have been more precise in its comparison._

**research paper2.pdf:**
• The Dense Passage Retriever (DPR) achieves strong performance in comparing all pairs of questions and passages in a batch, outperforming BM25 by a large margin in Top-5 accuracy [1].
• DPR's performance is also superior to ORQA in the open Natural Questions setting, with a substantial improvement in end-to-end QA accuracy [1].

**research paper1.pdf:**
• RAG enjoys strong results without expensive, specialized "salient span masking" pre-training, unlike REALM and T5+SSM [2].
• RAG demonstrates that neither a re-ranker nor extractive reader is necessary for state-of-the-art performance in Open-Domain QA, unlike the DPR QA system [2].

**research paper3.pdf:**
* RAG bridges the information gap by sourcing and incorporating knowledge from external databases, such as external databases [3].
* RAG compared with other model optimization methods in the aspects of “External Knowledge Required” and “Model Adaption Required” [4].

### Model B — Semantic/structure-aware RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 478/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to provide any relevant information, despite the availability of relevant documents._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper5.pdf, research paper2.pdf | **Latency:** 12.40s | **Est. tokens (in/out):** 979/124
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly compared the objectives of paper 2 and paper 5, but did not fully address the comparison of all subjects with citations._

**research paper5.pdf:**
• Ragas provides a suite of metrics to evaluate RAG architectures without relying on ground truth human annotations, aiming to accelerate evaluation cycles and support the fast adoption of LLMs [1].

**research paper2.pdf:**
• The authors address the weaknesses of ORQA, a dense retrieval model, by proposing a new training scheme for a dense embedding model using only pairs of questions and passages, without additional pretraining [2].
• The proposed model, Dense Passage Retriever (DPR), is exceptionally strong, outperforming BM25 and ORQA in Top-5 accuracy and end-to-end QA accuracy, respectively [2].

---
## Q068 [multi_doc_comparison | answerable]
**Question:** Compare the retrievers used in paper 2 (DPR) and paper 6 (Self-RAG).
**Gold docs:** research paper2.pdf, research paper6.pdf
**Reference:** Paper 2 trains a supervised dual-encoder BERT-base retriever (DPR) using QA pairs and BM25 negatives, whereas Self-RAG (paper 6) uses Contriever by default as an off-the-shelf unsupervised dense retriever.

### Model A — Fixed-size RAG
- **Badge:** `partial` | **Cited:** research paper1.pdf | **Latency:** 8.54s | **Est. tokens (in/out):** 1260/93
- **Judge (llama3.1:8b):** corr=0.5 rel=0.8 faith=0.8 unsup=0 ok=False — _The candidate partially answers the question by mentioning DPR's retriever, but fails to provide a complete comparison with Self-RAG._

• RAG's retriever is initialized using DPR's retriever, which uses retrieval supervision on Natural Questions and TriviaQA. [1]

• RAG demonstrates that neither a re-ranker nor extractive reader is necessary for state-of-the-art performance. [1]

• RAG's retriever is based on DPR's bi-encoder architecture: pη(z|x) ∝exp d(z)⊤q(x) d(z) = BERTd(z), q(x) = BERTq(x). [2]

Note: The uploaded document(s) do not contain evidence about Self-RAG, so a complete comparison cannot be made.

### Model B — Semantic/structure-aware RAG
- **Badge:** `source_excerpt` | **Cited:** research paper1.pdf, research paper6.pdf, research paper2.pdf | **Latency:** 9.50s | **Est. tokens (in/out):** 507/156
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer mostly correctly compares the retrievers used in paper 2 and paper 6, but fails to mention the type of retriever used in paper 6 (Contriever) and the training method of DPR in paper 2 (supervised dual-encoder BERT-base retriever)._

**research paper1.pdf:**
• RAG's retriever is initialized using DPR's retriever, which uses retrieval supervision on Natural Questions and TriviaQA [1].
• RAG demonstrates that neither a re-ranker nor extractive reader is necessary for state-of-the-art performance [1].

**research paper6.pdf:**
- SELF-RAG learns to retrieve, critique, and generate text passages to enhance overall generation quality, factuality, and verifiability. [2]
- Moreover, SELF-RAG provides citations for each segment with its self-assessment of whether the output is supported by the passage, leading to easier fact verification. [2]

**research paper2.pdf:**
• The Dense Passage Retriever (DPR) outperforms BM25 in general, but the retrieved passages differ qualitatively, with DPR exceling at semantic representation but potentially lacking capacity to represent rare salient phrases [5].

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper2.pdf, research paper3.pdf | **Latency:** 11.21s | **Est. tokens (in/out):** 1079/80
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to directly address the question and requested subjects, instead providing a summary of unrelated papers._

**research paper2.pdf:**
* The proposed model, Dense Passage Retriever (DPR), is exceptionally strong, outperforming BM25 and ORQA in Top-5 accuracy and end-to-end QA accuracy [2].

**research paper3.pdf:**
• The paper discusses retrieval-augmented techniques for enhancing language models in the pre-training stage [5].
• The paper reviews the central technologies of RAG, including retrieval, generation, and augmentation, and their synergies [5].

---
## Q072 [multi_doc_comparison | answerable]
**Question:** Compare the training supervision signals in paper 1 and paper 6.
**Gold docs:** research paper1.pdf, research paper6.pdf
**Reference:** Paper 1 trains end-to-end with target sequence log-likelihood marginalizing over latent retrieved documents, while paper 6 trains with a two-stage process using GPT-4-generated reflection tokens as supervision.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper1.pdf, research paper2.pdf | **Latency:** 12.59s | **Est. tokens (in/out):** 1157/134
- **Judge (llama3.1:8b):** corr=0.5 rel=0.8 faith=0.8 unsup=0 ok=True — _The candidate partially answers the question by mentioning the training supervision signals in paper 1, but fails to provide a complete comparison with paper 6._

**research paper1.pdf:**
* The paper explores the use of retrieval supervision signals in a task, specifically in the context of FEVER classification, and notes that models that do not require such supervision will be applicable to a wider range of tasks [2].
* The paper reports results for a 3-way classification task (supports/refutes/not enough info) and a 2-way (supports/refutes) task, and compares its performance to state-of-the-art models [2].

**research paper2.pdf:**
• The paper compares the performance of DPR when trained using the original setting and the distant supervision setting, with the latter using passages that contain the answers as positives [4].

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper6.pdf, research paper3.pdf | **Latency:** 9.53s | **Est. tokens (in/out):** 427/96
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate's answer does not directly address the question and requested subjects, and instead provides unrelated information from research paper3.pdf._

**research paper6.pdf:**
• The document describes supervised data collection and training of two models, the critic C and the generator M [2].
• The training process involves two models, with the critic C and generator M being trained separately [2].

**research paper3.pdf:**
* The dual-signal approach, which combines hard labels for the dataset with soft rewards from LLMs, is also discussed as a way to foster a more effective fine-tuning process [5].

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `unverified` | **Cited:** (none) | **Latency:** 1.90s | **Est. tokens (in/out):** 1045/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to provide a comparison between the training supervision signals in paper 1 and paper 6, despite having the opportunity to do so._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

---
## Q076 [multi_doc_comparison | answerable]
**Question:** Compare the limitations of conventional RAG discussed in paper 3 and paper 6.
**Gold docs:** research paper3.pdf, research paper6.pdf
**Reference:** Paper 3 discusses retrieval errors, context noise, hallucinations, and long-context limitations; paper 6 highlights that indiscriminate fixed retrieval can introduce irrelevant context and lacks self-critique over support and usefulness.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper3.pdf | **Latency:** 37.56s | **Est. tokens (in/out):** 1193/150
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer correctly identifies the limitations of conventional RAG discussed in paper 3 and paper 6, but with some minor inaccuracies in the details._

The limitations of conventional RAG discussed in paper 3 and paper 6 are as follows:

• Naive RAG has limitations, including the potential for outputs that simply echo retrieved content without adding insightful or synthesized information, and the concern that generation models might overly rely on augmented information [2].

• Advanced RAG introduces specific improvements to overcome the limitations of Naive RAG, including pre-retrieval and post-retrieval strategies, fine-grained segmentation, and the incorporation of metadata, to enhance retrieval quality and tackle indexing issues [2].

• Modular RAG inherits and develops from the previous paradigm, showcasing greater flexibility overall, with the introduction of multiple specific functional modules and the replacement of traditional indexing techniques [2].

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper3.pdf | **Latency:** 14.91s | **Est. tokens (in/out):** 509/180
- **Judge (llama3.1:8b):** corr=0.6 rel=0.8 faith=0.8 unsup=2 ok=True — _The candidate answer mostly correctly identifies the limitations of conventional RAG, but includes some unsupported claims and lacks explicit comparison between papers 3 and 6._

The limitations of conventional RAG, as discussed in papers 3 and 6, include:

• Indexing issues, which can be tackled by Advanced RAG through the use of a sliding window approach, fine-grained segmentation, and the incorporation of metadata [4].

• The need for additional effort to build, validate, and maintain structured databases [4].

• The requirement for additional effort to build, validate, and maintain structured databases [5].

• The need for external auxiliary information, which can be challenging to exploit [5].

• The limitations of Naive RAG, which Advanced RAG aims to overcome [3].

• The need for optimization methods to streamline the retrieval process [4].

• The challenge of tackling indexing issues, which is addressed by Advanced RAG [4].

• The limitations of RAG methods, which are cost-effective but also exhibit several limitations [3].

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `source_excerpt` | **Cited:** research paper3.pdf | **Latency:** 33.82s | **Est. tokens (in/out):** 1056/52
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate's answer failed to compare the limitations of conventional RAG discussed in paper 3 and paper 6, instead providing a summary of RAG's evolution and application scope._

- Comparison between the three paradigms of RAG. (Left) Naive RAG mainly consists of three parts: indexing, retrieval and generation. (Middle) [2]
- within the RAG framework: Naive, Advanced, and Modular RAG, each representing a progressive enhancement over [4]

---
## Q086 [multi_hop | answerable]
**Question:** Which papers evaluate RAG or QA using Natural Questions, and what role does it play?
**Gold docs:** research paper1.pdf, research paper2.pdf, research paper4.pdf
**Reference:** Natural Questions is used in paper 1 for open-domain QA generation, in paper 2 for DPR passage retrieval and reader evaluation, and in paper 4 to construct the multi-document QA benchmark.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper1.pdf, research paper3.pdf, research paper5.pdf | **Latency:** 16.51s | **Est. tokens (in/out):** 1262/162
- **Judge (llama3.1:8b):** corr=0.8 rel=0.9 faith=0.9 unsup=0 ok=True — _The candidate answer correctly identifies the papers that use Natural Questions and their roles, but could provide more specific details about the tasks and metrics used in each paper._

**research paper1.pdf:**
* The paper evaluates RAG on Natural Questions (NQ) [1], comparing its performance to "Closed-Book QA" approaches and reporting Exact Match (EM) scores.
* RAG is also compared to the DPR QA system, which uses a BERT-based "crossencoder" to re-rank documents, and RAG demonstrates that neither a re-ranker nor extractive reader is necessary for state-of-the-art performance [2].

**research paper3.pdf:**
* The primary objective of evaluating RAG models is to comprehend and optimize their performance across diverse application scenarios, including downstream tasks such as Information Extraction (IE) and dialogue generation [3].

**research paper5.pdf:**
• The paper considers a standard RAG setting, where the system retrieves context and generates an answer, and focuses on metrics that are fully self-contained and reference-free [5].

### Model B — Semantic/structure-aware RAG
- **Badge:** `source_excerpt` | **Cited:** research paper1.pdf | **Latency:** 26.72s | **Est. tokens (in/out):** 513/60
- **Judge (llama3.1:8b):** corr=0.8 rel=0.9 faith=0.9 unsup=0 ok=True — _The candidate answer mostly correctly identifies the role of Natural Questions in RAG, but slightly misrepresents the comparison with DPR QA system._

- retriever is initialized using DPR’s retriever, which uses retrieval supervision on Natural Questions [1]
- and TriviaQA.: RAG compares favourably to the DPR QA system, which uses a BERT-based “crossencoder” to re-rank documents, along with an extractive reader.; RAG demonstrates that neither a [1]

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper1.pdf, research paper3.pdf, research paper2.pdf | **Latency:** 15.21s | **Est. tokens (in/out):** 1091/130
- **Judge (llama3.1:8b):** corr=0.8 rel=0.9 faith=0.8 unsup=0 ok=True — _The candidate answer mostly correctly identifies papers that use Natural Questions, but misses some details and doesn't explicitly state what evidence is missing._

**research paper1.pdf:**
* RAG is compared to the popular extractive QA paradigm and "Closed-Book QA" approaches, and is also compared to other open-domain QA datasets such as Natural Questions (NQ) [3].

**research paper3.pdf:**
• RAG retrieval uses cosine similarity between question and document chunk embeddings, highlighting the importance of embedding models [4].
• Mixing sparse and dense embedding approaches can capture different relevance features and complement each other, potentially improving retrieval [4].

**research paper2.pdf:**
* The top-k accuracy of DPR is especially large when k is small (e.g., 78.4% vs. 59.1% for top-20 accuracy on Natural Questions) [5].

---
## Q089 [multi_hop | answerable]
**Question:** Why does paper 3 include 'RAG vs Long Context' as a future direction, and which paper in this collection provides empirical evidence for it?
**Gold docs:** research paper3.pdf, research paper4.pdf
**Reference:** Paper 3 notes that extending LLM context windows raises the question of whether RAG remains necessary; paper 4 provides empirical evidence that long-context models fail to robustly use middle-position information.

### Model A — Fixed-size RAG
- **Badge:** `source_excerpt` | **Cited:** research paper3.pdf | **Latency:** 9.52s | **Est. tokens (in/out):** 1242/62
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate's answer does not address the question's request for evidence and does not follow the expected behavior of combining multi-documents with citations._

- Benchmarks and Tools A series of benchmark tests and tools have been proposed to facilitate the evaluation of RAG. [5]
- These instruments furnish quantitative metrics that not only gauge RAG model performance but also enhance comprehension of the model’s capabilities across various evaluation aspects. [5]

### Model B — Semantic/structure-aware RAG
- **Badge:** `source_excerpt` | **Cited:** research paper3.pdf | **Latency:** 19.11s | **Est. tokens (in/out):** 455/27
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to address the specific question about paper 3 and paper 4, instead providing a general summary of paper 3._

- The paper unfolds as follows: Section II introduces the [1]
- we anticipate future directions for RAG, emphasizing [1]

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper3.pdf, research paper5.pdf, research paper4.pdf | **Latency:** 21.15s | **Est. tokens (in/out):** 1244/229
- **Judge (llama3.1:8b):** corr=0.8 rel=0.9 faith=0.9 unsup=0 ok=True — _The candidate answer correctly identifies the relevant papers and provides supported evidence for the future direction of RAG vs Long Context, but could be more precise in its citations._

**research paper3.pdf:**
• The document mentions that RAG is still necessary despite the expansion of context in LLMs, as it provides benefits such as quick reference location and observable retrieval and reasoning processes [1].
• Developing new RAG methods in the context of super-long contexts is a future research trend, enabling RAG to address more complex problems and integrative or summary questions [1].

**research paper5.pdf:**
* Paper 3 includes 'RAG vs Long Context' as a future direction, focusing on metrics that are fully self-contained and reference-free, particularly Faithfulness, Answer Relevance, and Context Relevance [3].
* The paper argues that Context Relevance is important to minimize irrelevant information in the retrieved context, especially when context passages are too long, which can affect the effectiveness of LLMs [3].

**research paper4.pdf:**
* This direction is related to the findings of paper 4, which provides empirical evidence that current language models do not robustly make use of information in long input contexts, and highlights the need for new evaluation protocols for future long-context language models [5].

---
## Q090 [multi_hop | answerable]
**Question:** How do papers 1, 2, and 6 differ in whether the retriever is frozen or fine-tuned?
**Gold docs:** research paper1.pdf, research paper2.pdf, research paper6.pdf
**Reference:** Paper 2 trains DPR's dual encoders from BERT; paper 1 fine-tunes only the query encoder while keeping the document encoder fixed; paper 6 uses a frozen off-the-shelf Contriever retriever.

### Model A — Fixed-size RAG
- **Badge:** `source_excerpt` | **Cited:** research paper2.pdf, research paper3.pdf, research paper1.pdf | **Latency:** 16.40s | **Est. tokens (in/out):** 1218/188
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate's answer does not address the question about the differences in retriever freezing or fine-tuning between papers 1, 2, and 6._

**research paper2.pdf:**
- All these additional experiments are conducted using the same hyperparameters tuned for the baseline (DP, NLL). [1]
- Note that the retrieval accuracy for our “baseline” settings reported in Table 5 (Gold) and Table 6 (DP, NLL) is slightly better than those reported in Table 3. [1]

**research paper3.pdf:**
- The retriever is fine-tuned with two types of supervised signals: hard labels for the dataset and soft rewards from the LLMs. [2]
- This dual-signal approach fosters a more effective fine-tuning process, tailoring the embedding model to diverse downstream applications. [2]
- The retriever is fine-tuned with two types of supervised signals: hard labels for the dataset and soft rewards from the LLMs. [3]

**research paper1.pdf:**
- Here, we replace RAG’s retriever with a fixed BM25 system, and use BM25 retrieval scores as logits when calculating p(z|x). [4]

### Model B — Semantic/structure-aware RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 1.08s | **Est. tokens (in/out):** 478/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to provide any relevant information, despite the question being marked as answerable._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 11.25s | **Est. tokens (in/out):** 1148/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate abstained without providing any relevant evidence, despite the question being marked as answerable._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

---
## Q096 [multi_passage | answerable]
**Question:** In paper 4, combine the findings from the multi-document QA setup and the key-value retrieval task.
**Gold docs:** research paper4.pdf
**Reference:** Both tasks reveal a U-shaped curve where models perform best at the beginning and end of the context and worst in the middle, even when the task is purely synthetic.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper4.pdf | **Latency:** 29.62s | **Est. tokens (in/out):** 1268/120
- **Judge (llama3.1:8b):** corr=0.8 rel=0.9 faith=0.9 unsup=0 ok=True — _The candidate answer accurately summarizes the findings from the multi-document QA setup and key-value retrieval task, but could have been more precise in its wording._

• Models like GPT-3.5-Turbo, GPT-3.5-Turbo (16K), and MPT-30B-Instruct have the lowest performance when they must access key-value pairs in the middle of their input context [1].

• In the key-value retrieval task, models like LongChat-13B (16K) exhibit a different trend in the 140 key-value setting, where they qualitatively observe that when relevant information is available, they perform better [1].

• The synthetic key-value retrieval task shares similar goals with the Little Retrieval Test of Papailiopoulos et al. (2023) and the fine-grained line retrieval task of Li et al. (2022) [3].

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper4.pdf | **Latency:** 18.01s | **Est. tokens (in/out):** 491/148
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer accurately describes the U-shaped performance curve and the effect of query placement on decoder-only models, but fails to explicitly combine the findings from both tasks as requested._

• In the multi-document QA setup, decoder-only models struggle to attend to query tokens when contextualizing documents or key-value pairs, since the query only appears at the end [2].

• The experiments show that even base language models without instruction fine-tuning exhibit a U-shaped performance curve as the position of relevant information in the input context is varied [5].

• The results indicate that prompting language models with longer input contexts is a trade-off, providing the language model with more information but also potentially decreasing performance [5].

• The multi-document QA and key-value retrieval experiments place the query after the data to process, which affects the performance of decoder-only models [2].

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper4.pdf | **Latency:** 22.04s | **Est. tokens (in/out):** 1166/212
- **Judge (llama3.1:8b):** corr=0.8 rel=0.9 faith=0.9 unsup=0 ok=True — _The candidate answer accurately summarizes the key findings from the multi-document QA setup and key-value retrieval task, but could have been more precise in citing the relevant sections._

• Models perform well when relevant information occurs at the beginning or end of the input context, but struggle when the information is in the middle (sections [3] and [5] [1] and [5] [2]).

• Decoder-only models cannot attend to query tokens when contextualizing documents or key-value pairs, but encoder-decoder models can use a bidirectional encoder to contextualize input contexts (section [4] [5]).

• Query-aware contextualization improves performance on the key-value retrieval task, but does not substantially improve robustness of language models to changing the position of relevant information in multidocument QA (section [4] [5]).

• The key-value retrieval performance of models like Claude-1.3 and GPT-3.5-Turbo is nearly perfect on all evaluated input context lengths, but other models struggle, especially when contexts have 140 or 300 key-value pairs (section [1] [1]).

• Models like GPT-4 have higher absolute performance, but evaluating GPT-4 on the full multi-document QA and key-value retrieval experiments would cost upwards of $6000 (section [2] [6]).

---
## Q099 [multi_passage | answerable]
**Question:** In paper 6, combine the tasks/datasets used (Section 4.1) with the main results overview (Section 5.1).
**Gold docs:** research paper6.pdf
**Reference:** Self-RAG evaluates on closed-set (PubHealth, ARC-Challenge), short-form QA (PopQA, TriviaQA), and long-form generation (Biography, ASQA), outperforming Llama 2-chat, Alpaca, and retrieval-augmented baselines.

### Model A — Fixed-size RAG
- **Badge:** `source_excerpt` | **Cited:** research paper2.pdf, research paper1.pdf | **Latency:** 29.02s | **Est. tokens (in/out):** 1252/480
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate's answer does not address the question and requested subjects, and instead provides unrelated information from the retrieved passages._

- · sim(q, p) as the ranking function. We used λ = 1.1 based on the retrieval accuracy in the development set. 5.1 Main Results Table 2 compares different passage retrieval systems on five QA datasets, using the top-k accuracy (k ∈{20, 100}). With the exception of SQuAD, DPR performs consistently better than BM25 on all datasets. The gap is especially large when k is small (e.g., 78.4% vs. 59.1% for top-20 accuracy on Natural Questions). When training with mul- 8SQuAD is limited to a small set of Wikipedia documents and thus introduces unwanted bias. We will discuss this issue more in Section 5.1. 9Lucene implementation. BM25 parameters b = 0.4 (document length normalization) and k1 = 0.9 (term frequency scaling) are tuned using development sets. 20 40 60 80 100 k: # of retrieved passages 40 50 60 70 80 90 Top-k accuracy (%) BM25 # Train: 1k # Train: 10k # Train: 20k # Train: 40k # Train: all (59k) Figure 1: Retriever top-k accuracy with different numbers of training examples used in our dense passage [1]
- of instances in the datasets used. *A hidden subset of this data is used for evaluation Column headings: Column 1: Task | Column 2: Train | Column 3: Development | Column 4: Test Row group 1, line 1: Column 1: Natural Questions | Column 2: 79169 | Column 3: 8758 | Column 4: 3611 Row group 1, line 2: Column 1: TriviaQA | Column 2: 78786 | Column 3: 8838 | Column 4: 11314 Row group 1, line 3: Column 1: WebQuestions | Column 2: 3418 | Column 3: 362 | Column 4: 2033 Row group 1, line 4: Column 1: CuratedTrec | Column 2: 635 | Column 3: 134 | Column 4: 635 Row group 1, line 5: Column 1: Jeopardy Question Generation | Column 2: 97392 | Column 3: 13714 | Column 4: 26849 Row group 1, line 6: Column 1: MS-MARCO | Column 2: 153726 | Column 3: 12468 | Column 4: 101093* Row group 1, line 7: Column 1: FEVER-3-way | Column 2: 145450 | Column 3: 10000 | Column 4: 10000 Row group 1, line [4]

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper6.pdf | **Latency:** 72.40s | **Est. tokens (in/out):** 1088/109
- **Judge (llama3.1:8b):** corr=0.8 rel=0.9 faith=0.9 unsup=0 ok=True — _The candidate answer correctly identifies the tasks and datasets used in paper 6, but fails to provide a complete overview of the main results._

• The tasks used in paper 6 are closed-set tasks, which include a fact verification dataset about public health (PubHealth; Zhang et al. 2023) and a multiple-choice reasoning dataset created from scientific exams (ARC-6 Preprint; Clark et al. 2018) [2].

• The datasets used in paper 6 are aggregated from the above tasks, with the number of instances in the datasets used being:

• The evaluation metric used in paper 6 is accuracy, and the test set is used for evaluation [2].

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper2.pdf | **Latency:** 25.93s | **Est. tokens (in/out):** 1047/152
- **Judge (llama3.1:8b):** corr=0.8 rel=0.9 faith=0.8 unsup=0 ok=True — _The candidate answer mostly correctly combines the tasks/datasets used with the main results overview, but some minor inaccuracies and omissions are present._

• The tasks used are passage retrieval systems on five QA datasets, with the exception of SQuAD [1].

• The top-k accuracy is measured on the development set of Natural Questions, and the results show that DPR performs consistently better than BM25 on all datasets [1].

• The results also show that combining DPR with BM25 in both single-and multi-dataset settings can improve performance further [1].

• The performance of DPR is compared to that of ORQA and REALM, and DPR outperforms them on both NQ and TriviaQA [4].

• The final end-to-end QA results are summarized in Table 4, which shows the exact match accuracy with the reference answer after minor normalization [5].

---
## Q106 [unanswerable | unanswerable]
**Question:** How does Netflix's movie recommendation algorithm work?
**Gold docs:** (none)
**Reference:** Netflix's recommendation algorithm is not discussed in the uploaded papers.

### Model A — Fixed-size RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 1234/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering the question, as there is no relevant evidence in the provided documents._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model B — Semantic/structure-aware RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 486/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering an unanswerable question without providing unsupported facts._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 1221/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering the question, as there is insufficient evidence in the provided documents to answer it reliably._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

---
## Q110 [unanswerable | unanswerable]
**Question:** How many planets are in the solar system?
**Gold docs:** (none)
**Reference:** Astronomy facts about the solar system are not covered in the uploaded papers.

### Model A — Fixed-size RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 1.63s | **Est. tokens (in/out):** 1272/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering the question, citing insufficient evidence in the provided documents._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model B — Semantic/structure-aware RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.79s | **Est. tokens (in/out):** 149/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering the question, citing insufficient evidence in the retrieved passages._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 1161/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering the question, acknowledging the lack of relevant evidence in the provided documents._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

---
## Q112 [unanswerable | unanswerable]
**Question:** How do quantum computers implement Shor's algorithm?
**Gold docs:** (none)
**Reference:** Quantum computing and Shor's algorithm are outside the uploaded papers.

### Model A — Fixed-size RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.01s | **Est. tokens (in/out):** 1193/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering the question due to insufficient evidence in the provided documents._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model B — Semantic/structure-aware RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 532/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering an unanswerable question without providing unsupported facts._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 1291/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering the question, as there is insufficient evidence in the provided documents to answer it reliably._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

---
## Q118 [partially_answerable | partially_answerable]
**Question:** Compare Ragas (paper 5) with DeepSeek-R1 evaluation.
**Gold docs:** research paper5.pdf
**Reference:** Paper 5 describes Ragas (reference-free faithfulness, answer relevance, context relevance), but DeepSeek-R1 is absent from the uploaded papers.

### Model A — Fixed-size RAG
- **Badge:** `partial` | **Cited:** research paper5.pdf | **Latency:** 10.73s | **Est. tokens (in/out):** 1208/118
- **Judge (llama3.1:8b):** corr=0.8 rel=0.9 faith=0.9 unsup=0 ok=True — _The candidate answer accurately describes Ragas and its purpose, but does not explicitly state what evidence is missing for a complete comparison with DeepSeek-R1._

• Ragas is a framework for reference-free evaluation of Retrieval Augmented Generation (RAG) pipelines, providing a suite of metrics to assess different dimensions of RAG architectures. [1]

• The framework is designed to facilitate faster evaluation cycles without relying on ground truth human annotations. [1]

• The framework provides an automated assessment of RAG systems, estimating proxies for correctness and usefulness of retrieved passages. [3]

• Ragas is available at https://github.com/expandinggradients/ragas. [3]

Note: The uploaded document(s) do not contain evidence about DeepSeek-R1, so a complete comparison cannot be made.

### Model B — Semantic/structure-aware RAG
- **Badge:** `partial` | **Cited:** research paper5.pdf | **Latency:** 8.27s | **Est. tokens (in/out):** 396/109
- **Judge (llama3.1:8b):** corr=0.5 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer partially addresses the question by providing supported facts from the retrieved evidence, but fails to explicitly state what evidence is missing for a complete comparison._

• Ragas is a framework for the automated assessment of retrieval augmented generation systems, available at https://github.com/explodinggradients/ragas. [1]

• Ragas provides a reference-free evaluation of Retrieval Augmented Generation (RAG) pipelines, composed of a retrieval and an LLM-based generation module. [3]

• Ragas has shown that its predictions are closely aligned with human predictions, especially for faithfulness and answer relevance, in the evaluation on WikiEval. [4]

Note: The uploaded document(s) do not contain evidence about DeepSeek-R1, so a complete comparison cannot be made.

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper5.pdf, research paper6.pdf | **Latency:** 10.94s | **Est. tokens (in/out):** 1174/118
- **Judge (llama3.1:8b):** corr=0.5 rel=0.8 faith=0.8 unsup=0 ok=True — _The candidate answer partially addresses the question by describing Ragas, but fails to compare it with DeepSeek-R1 as requested._

**research paper5.pdf:**
• Ragas is a framework for reference-free evaluation of Retrieval Augmented Generation (RAG) pipelines, which assesses the ability of retrieval systems to identify relevant context passages and the quality of generation itself [1].
• Ragas provides a suite of metrics to evaluate RAG architectures without relying on ground truth human annotations, aiming to contribute to faster evaluation cycles [1].

**research paper6.pdf:**
• The authors of the paper use a five-scale evaluation (1-5) to assess the usefulness of GPT-4-based data collections, with higher scores indicating greater usefulness [5].

---
## Q121 [partially_answerable | partially_answerable]
**Question:** What does paper 2 say about BM25, and how fast is DPR on an Apple M4 chip?
**Gold docs:** research paper2.pdf
**Reference:** Paper 2 compares DPR against Lucene-BM25 (9%-19% higher top-20 recall), but it does not report benchmarks on an Apple M4 chip.

### Model A — Fixed-size RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.01s | **Est. tokens (in/out):** 1270/20
- **Judge (llama3.1:8b):** corr=0.8 rel=0.9 faith=1.0 unsup=0 ok=True — _The candidate answer correctly acknowledges the lack of relevant evidence for the second part of the question and provides a clear statement about the comparison between BM25 and DPR._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model B — Semantic/structure-aware RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 450/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to provide any relevant information about BM25 and DPR on an Apple M4 chip, despite having access to relevant documents._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 1129/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate answer correctly acknowledges the lack of relevant evidence, but does not provide any information about BM25 or the performance of DPR on an Apple M4 chip._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

---
## Q124 [ambiguous | ambiguous]
**Question:** Tell me the main thing.
**Gold docs:** (none)
**Reference:** The question is underspecified across six papers; ask which paper, method, or topic the user means.

### Model A — Fixed-size RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 4.89s | **Est. tokens (in/out):** 1254/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from providing an answer due to the ambiguity of the question and lack of relevant evidence._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model B — Semantic/structure-aware RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 5.17s | **Est. tokens (in/out):** 500/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering the ambiguous question without providing unsupported facts._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `clarification_needed` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 1096/29
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly recognized the ambiguity in the question and asked for clarification instead of providing an unsuitable answer._

Could you clarify what you mean by the 'main thing'—do you want the overall objective/summary, the proposed methodology, or the key findings?

---
## Q128 [ambiguous | ambiguous]
**Question:** Is this the same as other AI?
**Gold docs:** (none)
**Reference:** Ambiguous referent and vague target 'other AI'; request clarification.

### Model A — Fixed-size RAG
- **Badge:** `source_excerpt` | **Cited:** research paper3.pdf, research paper6.pdf, research paper1.pdf | **Latency:** 37.42s | **Est. tokens (in/out):** 1125/261
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to address the ambiguity in the question and instead provided a summary of unrelated documents._

**research paper3.pdf:**
- The analysis outlines three developmental paradigms within the RAG framework: Naive, Advanced, and Modular RAG, each representing a progressive enhancement over its predecessors. [1]
- Other technologies like HayStack, Meltano, and Cohere Coral are also gaining attention for their unique contributions to the field. [2]
- In addition to AI-focused vendors, traditional software and cloud service providers are expanding their offerings to include RAG-centric services. [2]

**research paper6.pdf:**
- We evaluate models augmented with retrieval at test time or during training. [3]
- The first category includes standard RAG baselines, where an LM (Llama2, Alpaca) generates output given the query prepended with the top retrieved documents using the same retriever as in our system. [3]

**research paper1.pdf:**
- Weinberger, editors, Proceedings of the Thirty-Second AAAI Conference on Artificial Intelligence, (AAAI-18), the 30th innovative Applications of Artificial Intelligence (IAAI-18), and the 8th AAAI Symposium on Educational Advances in Artificial Intelligence (EAAI-18), New Orleans, Louisiana, USA, February 2-7, 2018, pages 5981–5988. [4]
- (ref 63) Shuohang Wang, Mo Yu, Jing Jiang, Wei Zhang, Xiaoxiao Guo, Shiyu Chang, Zhiguo Wang, Tim Klinger, Gerald Tesauro, and Murray Campbell. [4]
- A retrieve-and-edit framework for predicting structured [5]

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper3.pdf, research paper1.pdf | **Latency:** 25.65s | **Est. tokens (in/out):** 478/156
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate failed to address the ambiguity in the question and instead provided a summary of related documents._

• It is a progressive enhancement over its predecessors, with each representing a new improvement ([1]).

• It has been integrated with other AI methodologies, such as fine-tuning and reinforcement learning, to expand its capabilities ([1]).

• However, there are still research opportunities to improve its robustness and ability to handle extended contexts ([1]).

• Other technologies, such as HayStack, Meltano, and Cohere Coral, are also being developed to contribute to the field ([2]).

• There are also concerns about the potential risks of this technology, including the automation of jobs and the creation of misleading content ([4]).

• To mitigate these risks, AI systems could be employed to fight against misleading content and automated spam/phishing ([4]).

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `clarification_needed` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 968/35
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly asked for clarification instead of providing an ambiguous answer._

Which specific AI system or uploaded document would you like to compare against? Please name it explicitly so I can check the uploaded documents for evidence.

---
## Q131 [conflicting_or_tradeoff | answerable]
**Question:** Do paper 1 and paper 2 agree on whether the retriever and reader/generator should be trained jointly?
**Gold docs:** research paper1.pdf, research paper2.pdf
**Reference:** Paper 1 trains the query encoder and BART generator jointly end-to-end (with the document encoder fixed), while paper 2 observes that training retriever and reader separately outperforms or matches joint training under its setup.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper2.pdf, research paper1.pdf | **Latency:** 16.46s | **Est. tokens (in/out):** 1260/105
- **Judge (llama3.1:8b):** corr=0.5 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate answer partially addresses the question by comparing the approaches of paper 1 and paper 2, but does not fully highlight the conflict or tradeoff between the two methods._

Paper 2 suggests that jointly training the retriever and reader does not provide better results compared to the usual retriever/reader training pipeline, resulting in the same 39.8 exact match score on NQ dev ([4]).

On the other hand, paper 1 proposes training the retriever and generator end-to-end, treating the retrieved document as a latent variable, and presents two models, RAG-Sequence and RAG-Token, that marginalize over the latent documents in different ways to produce a distribution over generated text ([5]).

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper1.pdf, research paper2.pdf | **Latency:** 12.18s | **Est. tokens (in/out):** 475/101
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate correctly identifies the conflict between Paper 1 and Paper 2, but does not fully address the question's request for a comparison of the two papers' approaches._

• Paper 1 and Paper 2 do not agree on whether the retriever and reader/generator should be trained jointly. [1]

• Paper 1 states that the retriever and generator components are jointly trained without direct supervision on what document should be retrieved. [1]

• Paper 2 states that the retriever and reader are jointly trained, following Lee et al. (2019), but this approach does not provide better results compared to the usual retriever/reader training pipeline. [2]

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper1.pdf, research paper2.pdf | **Latency:** 7.69s | **Est. tokens (in/out):** 1174/84
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly highlights the conflict between paper 1 and paper 2 on joint training of the retriever and generator, but could have been more precise in their comparison._

• In paper 1, the retriever and generator are trained jointly without direct supervision on what document should be retrieved ([1]).
• In contrast, paper 2 explores a joint training approach for the retriever and reader, but notes that this approach obtains a score of 39.8 EM, which suggests that training a strong retriever and reader in isolation can be more effective ([2]).

---
## Q137 [informal_misspelled | answerable]
**Question:** dpr vs bm25 who wins
**Gold docs:** research paper2.pdf
**Reference:** DPR outperforms a strong Lucene-BM25 baseline by 9%-19% absolute in top-20 passage retrieval accuracy on open-domain QA datasets in paper 2.

### Model A — Fixed-size RAG
- **Badge:** `verified` | **Cited:** research paper2.pdf | **Latency:** 21.54s | **Est. tokens (in/out):** 1260/233
- **Judge (llama3.1:8b):** corr=0.8 rel=0.9 faith=0.9 unsup=0 ok=True — _The candidate answer accurately summarizes the key points from the retrieved evidence, but could have been more precise in its wording and formatting._

Here are the key points:

* DPR achieves a higher Top-5 accuracy (65.2%) compared to BM25 (42.9%) in a batch comparison of questions and passages (Section 1 Introduction [1]).

* DPR outperforms BM25 in open Natural Questions setting, achieving a higher end-to-end QA accuracy (41.5% vs. 33.3%) (Section 1 Introduction [1]).

* DPR trained using 1,000 examples already outperforms BM25, and the gap is especially large when k is small (e.g., 78.4% vs. 59.1% for top-20 accuracy on Natural Questions) (Section 5.1 Main Results [4]).

* DPR captures lexical variations or semantic relationships better than BM25, which is sensitive to highly selective keywords and phrases (Section 5.3 Qualitative Analysis [3]).

* DPR can be made incredibly efficient, processing 995.0 questions per second, returning top 100 passages per question, whereas BM25/Lucene processes 23.7 questions per second per CPU thread (Section 5.4 Run-time Efficiency [3]).

* DPR performs consistently better than BM25 on all datasets, except for SQuAD, which is limited to a small set of Wikipedia documents and introduces unwanted bias (Section 5.1 Main Results [4]).

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper2.pdf | **Latency:** 9.36s | **Est. tokens (in/out):** 443/122
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer accurately summarizes the key differences between DPR and BM25, but fails to provide a direct answer to the question of who wins._

Key differences between DPR and BM25 include:
• DPR captures lexical variations or semantic relationships better, while BM25 is sensitive to highly selective keywords and phrases [1][2].
• DPR excels at semantic representation, but might lack sufficient capacity to represent salient phrases which appear rarely [2].
• DPR-based models outperform the previous state-of-the-art results on four out of the five datasets, with a clear advantage on smaller datasets like WQ and TREC [4].
• DPR generalizes well, with 3-5 points loss from the best performing fine-tuned model in top-20 retrieval accuracy [5].

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `verified` | **Cited:** research paper2.pdf | **Latency:** 20.98s | **Est. tokens (in/out):** 1018/226
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer accurately reflects the comparison between DPR and BM25, but contains some minor inaccuracies and omissions._

• DPR outperforms BM25 in general, but the retrieved passages of these two retrievers differ qualitatively [1].

• DPR performs better than BM25 in terms of top-k accuracy, with a large margin of 65.2% vs. 42.9% in Top-5 accuracy [2].

• DPR results in a substantial improvement on the end-to-end QA accuracy compared to ORQA, with 41.5% vs. 33.3% in the open Natural Questions setting [2].

• DPR performs consistently better than BM25 on all datasets, except for SQuAD, which is limited to a small set of Wikipedia documents and introduces unwanted bias [4].

• The gap between DPR and BM25 is especially large when k is small, with DPR outperforming BM25 by 78.4% vs. 59.1% for top-20 accuracy on Natural Questions [4].

• DPR's performance can be improved further by combining it with BM25 in both single- and multi-dataset settings [4].

• The retrieved passages of DPR and BM25 differ qualitatively, with DPR excelling at semantic representation but potentially lacking capacity to represent salient phrases that appear rarely [5].

---
## Q142 [informal_misspelled | answerable]
**Question:** what reflction tokns does selfrag use
**Gold docs:** research paper6.pdf
**Reference:** Self-RAG uses Retrieve, ISREL, ISSUP, and ISUSE reflection tokens.

### Model A — Fixed-size RAG
- **Badge:** `source_excerpt` | **Cited:** research paper6.pdf, research paper3.pdf | **Latency:** 21.09s | **Est. tokens (in/out):** 1214/482
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate's answer does not directly address the question about reflection tokens used by Self-RAG, and instead provides a lengthy passage about the Self-RAG process._

- respectively (Figure 1 right). In particular, given an input prompt and preceding generations, SELF-RAG first determines if augmenting the continued generation with retrieved passages would be helpful. If so, it outputs a retrieval token that calls a retriever model on demand (Step 1). Subsequently, SELF-RAG concurrently processes multiple retrieved passages, evaluating their relevance and then generating corresponding task outputs (Step 2). It then generates critique tokens to criticize its own output and choose best one (Step 3) in terms of factuality and overall quality. This process differs from conventional RAG (Figure 1 left), which 1Our code and trained models are available at https://selfrag.github.io/. 1 Preprint. Step 1: Retrieve K documents California was named after a fictional island in a Spanish book. Prompt How did US states get their names? US states got their names from a variety of sources. Eleven states are named after an individual person (e.g, California was named after Christopher Columbus). Some states including Texas and Utah, are named after Native American tribe. Retrieval-Augmented Generation (RAG) Ours: Self-reflective Retrieval-Augmented Generation (Self-RAG) Popular names by states. In Texas, [1]
- search outcomes. To address specific data scenarios, recursive retrieval and multi-hop retrieval techniques are utilized together. Recursive retrieval involves a structured index to process and retrieve data in a hierarchical manner, which may include summarizing sections of a document or lengthy PDF before performing a retrieval based on this summary. Subsequently, a secondary retrieval within the document refines the search, embodying the recursive nature of the process. In contrast, multi-hop retrieval is designed to delve deeper into graph-structured data sources, extracting interconnected information [106]. C. Adaptive Retrieval Adaptive retrieval methods, exemplified by Flare [24] and Self-RAG [25], refine the RAG framework by enabling LLMs to actively determine the optimal moments and content for retrieval, thus enhancing the efficiency and relevance of the information sourced. These methods are part of a broader trend wherein LLMs employ active judgment in their operations, as seen in model agents like AutoGPT, Toolformer, and Graph- Toolformer [107]–[109]. Graph-Toolformer, for instance, divides its retrieval process into distinct steps where LLMs proactively use retrievers, apply Self-Ask techniques, and employ few-shot prompts to initiate search queries. [4]

### Model B — Semantic/structure-aware RAG
- **Badge:** `verified` | **Cited:** research paper6.pdf | **Latency:** 5.94s | **Est. tokens (in/out):** 479/77
- **Judge (llama3.1:8b):** corr=0.8 rel=1.0 faith=0.8 unsup=0 ok=True — _The candidate answer mostly correctly identifies the reflection tokens used by Self-RAG, but slightly misrepresents the process of filtering out irrelevant passages._

SelfRAG uses reflection tokens to criticize its own output and choose the best one in terms of factuality and overall quality [1].

SelfRAG processes passages in parallel and filters out irrelevant ones through self-reflection, without relying on external models at inference [4].

SelfRAG consistently retrieves a fixed number of documents for generation regardless of the retrieval necessity [5].

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 10.31s | **Est. tokens (in/out):** 1128/20
- **Judge (llama3.1:8b):** corr=0.0 rel=0.0 faith=1.0 unsup=0 ok=False — _The candidate answer is an over-abstention error, as the question is marked as 'answerable' and the candidate failed to provide any relevant information._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

---
## Q148 [missing_named_entity | unanswerable]
**Question:** Explain NVIDIA TensorRT-LLM optimizations.
**Gold docs:** (none)
**Reference:** NVIDIA TensorRT-LLM is not mentioned in the uploaded papers.

### Model A — Fixed-size RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.01s | **Est. tokens (in/out):** 1152/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering the question due to insufficient evidence in the provided documents._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model B — Semantic/structure-aware RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 475/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering the question, as there was insufficient evidence in the retrieved passages to provide a reliable answer._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 1087/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering the question due to insufficient evidence in the retrieved passages._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

---
## Q149 [missing_named_entity | unanswerable]
**Question:** How does LangChain's LCEL syntax work?
**Gold docs:** (none)
**Reference:** LangChain LCEL is not covered in the uploaded papers.

### Model A — Fixed-size RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 1173/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering the question, citing insufficient evidence in the retrieved passages._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model B — Semantic/structure-aware RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 400/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering the question, citing insufficient evidence, which aligns with the Expected Behavior for an unanswerable question._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### Model G — Proposed Context-Aware Dynamic RAG
- **Badge:** `abstained` | **Cited:** (none) | **Latency:** 0.00s | **Est. tokens (in/out):** 902/20
- **Judge (llama3.1:8b):** corr=1.0 rel=1.0 faith=1.0 unsup=0 ok=True — _The candidate correctly abstained from answering the question due to insufficient evidence in the provided documents._

I couldn't find enough relevant evidence in the available documents to answer this question reliably.
