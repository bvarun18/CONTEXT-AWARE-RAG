# Targeted Verification Re-check & Unseen DOCX Validation (`paper_eval_v2`)

## 1. Multi-Doc Guard Re-check (`Q068`, `Q072`, `U016`, `U025`)

### Q068 — `partial` (`verified=False`)
**Question:** Compare the retrievers used in paper 2 (DPR) and paper 6 (Self-RAG).  
**Cited:** research paper2.pdf | **Missing:** document 6 | **Latency:** 17.4s

**research paper2.pdf:**
* The proposed model, Dense Passage Retriever (DPR), is trained to maximize the inner products of question and relevant passage vectors, and achieves strong performance in Top-5 accuracy and end-to-end QA accuracy [3].

Note: Supporting evidence for document 6 was not found in the retrieved passages, so a complete comparison cannot be made.

### Q072 — `partial` (`verified=False`)
**Question:** Compare the training supervision signals in paper 1 and paper 6.  
**Cited:** research paper1.pdf | **Missing:** document 6 | **Latency:** 6.67s

**research paper1.pdf:**
• FEVER is a retrieval problem coupled with an entailment reasoning task, requiring classification of natural language claims as supported, refuted, or unverifiable from Wikipedia [5].

Note: Supporting evidence for document 6 was not found in the retrieved passages, so a complete comparison cannot be made.

### U016 — `partial` (`verified=False`)
**Question:** Compare how paper 1 and paper 5 address factual grounding in generated answers.  
**Cited:** research paper5.pdf | **Missing:** document 1 | **Latency:** 6.92s

**research paper5.pdf:**
• The authors discuss the importance of stable factual grounding in generated answers, noting that different samples are likely to be semantically similar for factual answers, but less so for hallucinated ones [1].
• The authors also discuss the use of ground truth answers and pre-trained models (e.g. BERT) to evaluate the similarity between generated answers and reference answers, highlighting the reliance on reference answers in most approaches [1].

Note: Supporting evidence for document 1 was not found in the retrieved passages, so a complete comparison cannot be made.

### U025 — `partial` (`verified=False`)
**Question:** Compare paper 2's DPR retriever with Meta Llama 4 Maverick.  
**Cited:** research paper2.pdf, research paper1.pdf | **Missing:** Maverick | **Latency:** 24.31s

• The DPR-based model focuses on learning a strong passage retrieval model using pairs of questions and answers. [1]

• The pipeline training approach of DPR is compared to joint learning, and the former outperforms the latter on Natural Questions. [1]

• The DPR retriever is used in conjunction with a pre-trained seq2seq transformer and a dense vector index of Wikipedia. [2]

• The DPR retriever is a general-purpose neural retriever that provides latent documents conditioned on the input. [2]

• The DPR retriever is used in conjunction with a pre-trained seq2seq model to generate output. [2]

• The DPR retriever is used in conjunction with a dense vector index of Wikipedia to provide additional memory. [2]

Note: The uploaded document(s) do not contain evidence about Maverick, so a complete comparison cannot be made.

## 2. Unseen Document-Format Validation (`firstreview2.docx`)

### D01 [single_doc_factual] — `abstained` (expected `answer_grounded_no_fake_number`, expanded anchors `0`)
**Question:** What accuracy percentage did our system achieve?  

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### D02 [methodology] — `verified` (expected `answer_grounded_with_citation`, expanded anchors `0`)
**Question:** How does hybrid retrieval work in our proposed system?  

• The system first performs dense retrieval using a sentence/document embedding model and BM25 lexical retrieval for a user query [1].

• It then performs hybrid retrieval by combining the results of dense retrieval and BM25 lexical retrieval [1].

• If the retrieved information is insufficient, the system selectively adds relevant neighboring chunks to provide the required context [1].

• The system uses dynamic chunking, which constructs chunks within minimum and maximum size constraints, enriches them with document and section metadata, and indexes them using both dense embeddings and BM25 lexical retrieval [2].

• At query time, a Query/Intent Analyzer helps determine the required context, and hybrid retrieval is followed by reranking and selective context expansion using relevant neighboring chunks [2].

• The final context is supplied to the LLM for grounded answer generation [2].

• The system compares fixed-size RAG, semantic/structure-aware RAG, and context-aware dynamic RAG under controlled conditions, evaluating metrics such as retrieval quality, evidence coverage, answer correctness, faithfulness, answer relevance, retrieved-token count, latency, and measurable computational cost [3, 4, 5].

### D03 [missing_named_entity] — `abstained` (expected `abstained`, expanded anchors `0`)
**Question:** Give about ChatGPT  

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

### D04 [partially_answerable] — `partial` (expected `partial`, expanded anchors `0`)
**Question:** How is ChatGPT different from this project?  

• The proposed system combines information retrieval with large language model (LLM) generation by retrieving relevant information from an external document collection and providing that evidence to the LLM during answer generation. [2]

• The system performs hybrid retrieval, reranking, and selective context expansion using relevant neighboring chunks when the initially retrieved evidence is insufficient. [2]

• The proposed dynamic RAG is compared with fixed-size and semantic/structure-aware RAG using retrieval quality, evidence coverage, answer quality, faithfulness, latency, and computational-cost metrics. [5]

Note: The uploaded document(s) do not contain evidence about ChatGPT, so a complete comparison cannot be made.

### D05 [ambiguous] — `clarification_needed` (expected `clarification_needed`, expanded anchors `0`)
**Question:** explain this  

Your question is a bit broad—which part of the uploaded document(s) would you like explained (for example: objective, methodology, architecture, technologies, limitations, or results)?

### D06 [unanswerable] — `abstained` (expected `abstained`, expanded anchors `0`)
**Question:** What is the capital of Japan?  

I couldn't find enough relevant evidence in the available documents to answer this question reliably.

