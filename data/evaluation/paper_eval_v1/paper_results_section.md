# Results and Discussion (Draft from Measured `paper_eval_v1` Data)

## Experimental Setup
We evaluated three chunking strategies—**Fixed-size** (`180` words, `30`-word overlap), **Semantic/structure-aware** (`target=180`, `min=60`, `max=260`, cosine shift threshold `0.55`), and the proposed **Context-Aware Dynamic** chunker (structure-aware boundaries, PDF noise filtering, row-wise table splitting with repeated headers, parent-intro merging, and lexical coherence splitting)—on six peer-reviewed RAG research PDFs (`research paper1.pdf`–`6.pdf`). A 150-question dataset (`30` development, `120` held-out test) spanning 12 categories was constructed with 235 verbatim-verified gold evidence spans; a separate 20-question condition includes `firstreview2.docx`. All strategies share identical embeddings (`all-MiniLM-L6-v2`), hybrid FAISS+BM25 retrieval (`candidate_k=30`), cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`), and generation (`llama3.2:3b` via Ollama). Answer quality was judged independently by `llama3.1:8b` (distinct from the generator's internal verifier).

## Corpus Representation and Efficiency
- **fixed_size:** `438` chunks (mean `179.04` words, min/max `41/180`, `<40w`: `0`, `>300w`: `0`, `≤1w`: `0`).
- **semantic_structure:** `1008` chunks (mean `64.44` words, min/max `1/2105`, `<40w`: `106`, `>300w`: `6`, `≤1w`: `8`).
- **dynamic:** `492` chunks (mean `149.06` words, min/max `11/353`, `<40w`: `22`, `>300w`: `1`, `≤1w`: `0`).

## Retrieval, Evidence Coverage, and Ablations (Held-out Test Split)
- **A_fixed_shared:** MRR `0.941`, R@3 `0.918`, R@5 `0.968`, nDCG@10 `0.926`, Span@5 `0.656`, Fact@5 `0.726`, ContextTokens@5 `1197`, Median Latency `2213.2 ms`.
- **B_semantic_shared:** MRR `0.907`, R@3 `0.943`, R@5 `0.950`, nDCG@10 `0.901`, Span@5 `0.603`, Fact@5 `0.665`, ContextTokens@5 `456`, Median Latency `998.8 ms`.
- **C_dynamic_shared:** MRR `0.911`, R@3 `0.920`, R@5 `0.945`, nDCG@10 `0.901`, Span@5 `0.675`, Fact@5 `0.752`, ContextTokens@5 `1067`, Median Latency `2171.3 ms`.
- **D_dynamic_no_rerank:** MRR `0.844`, R@3 `0.888`, R@5 `0.977`, nDCG@10 `0.870`, Span@5 `0.572`, Fact@5 `0.681`, ContextTokens@5 `1082`, Median Latency `17.1 ms`.
- **E_dynamic_no_bm25:** MRR `0.871`, R@3 `0.915`, R@5 `0.950`, nDCG@10 `0.880`, Span@5 `0.618`, Fact@5 `0.700`, ContextTokens@5 `1072`, Median Latency `1321.5 ms`.
- **F_dynamic_no_expand:** MRR `0.870`, R@3 `0.898`, R@5 `0.985`, nDCG@10 `0.889`, Span@5 `0.627`, Fact@5 `0.715`, ContextTokens@5 `1087`, Median Latency `2156.3 ms`.
- **G_dynamic_full:** MRR `0.870`, R@3 `0.898`, R@5 `0.985`, nDCG@10 `0.889`, Span@5 `0.592`, Fact@5 `0.700`, ContextTokens@5 `1080`, Median Latency `2325.8 ms`.

## Answer Quality and Verification Honesty
- **A_fixed_shared:** Correctness `0.583`, Relevance `0.689`, Faithfulness `0.939`, Behavior OK `0.694`, False Verified `0/17` (`0.000`), Abstention OK `1.000`, Over-Abstention `0.148`.
- **B_semantic_shared:** Correctness `0.542`, Relevance `0.628`, Faithfulness `0.939`, Behavior OK `0.639`, False Verified `3/17` (`0.176`), Abstention OK `1.000`, Over-Abstention `0.222`.
- **G_dynamic_full:** Correctness `0.569`, Relevance `0.650`, Faithfulness `0.961`, Behavior OK `0.667`, False Verified `4/20` (`0.200`), Abstention OK `1.000`, Over-Abstention `0.222`.

## Key Threats to Validity and Limitations
1. **Small, correlated corpus:** Six research papers on closely related RAG topics share vocabulary (e.g., `BM25`, `RAG`, `DPR`, `Wikipedia`), causing strong lexical overlap across papers and correlated errors across questions.
2. **Provisional labels:** All 170 questions and 235 spans were agent-authored and programmatically verified for verbatim presence, but still require independent human review before camera-ready submission.
3. **Semantic baseline configuration:** The default `similarity_threshold=0.55` on `all-MiniLM-L6-v2` produces aggressive over-segmentation; tuning it on dev data would give a stronger semantic baseline.
4. **Automated judge & 3B generator:** Using `llama3.1:8b` as an independent judge removes self-verification circularity, yet small-model LLM judges carry prompt sensitivity and should be calibrated against human annotations.
5. **Hardware & timing:** Measurements reflect local CPU-heavy retrieval/reranking and local Ollama inference; warm cached BM25 scores are identical to fresh BM25 scoring while isolating query latency.
6. **Statistical power:** Because 120 test questions share only 6 source documents, paired bootstrap CIs capture question-level variation but may understate document-level variance.
