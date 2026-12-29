# Reproduction Instructions (`paper_eval_v1`)

## Environment & Models
- Python venv: `.venv/Scripts/python.exe` (Windows)
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Cross-encoder reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Generator & internal verifier (Ollama): `llama3.2:3b`
- Independent external judge (Ollama): `llama3.1:8b`
- Random seed: `42` | Bootstrap resamples: `2000`
- Token estimation: `whitespace_words * 1.33` (tiktoken not installed)

## Exact Commands
```powershell
# 1. Run unit tests
.venv\Scripts\python.exe -m pytest tests/test_dynamic_chunker.py -v

# 2. Rebuild and verify all 170 questions & 235 verbatim gold spans
.venv\Scripts\python.exe src/evaluation/build_paper_eval_dataset.py

# 3. Build indexes & run full 150 x 7 retrieval/ablation/efficiency evaluation
.venv\Scripts\python.exe src/evaluation/run_paper_eval.py --force-rebuild

# 4. Run live Ollama answer generation (llama3.2:3b) + independent judge (llama3.1:8b)
.venv\Scripts\python.exe src/evaluation/run_paper_answer_eval.py

# 5. Regenerate SVG plots & Markdown reports
.venv\Scripts\python.exe src/evaluation/generate_paper_reports.py
```

Historical directories `data/evaluation/fresh_pilot_six_papers/` and `data/evaluation/results/` are untouched.
