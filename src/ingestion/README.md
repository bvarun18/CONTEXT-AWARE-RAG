# Document Ingestion, Embeddings, and Index Preparation

## 1. Overview

This module implements the ingestion and indexing preparation stages of the Context-Aware Retrieval-Augmented Generation (RAG) project.

It extracts text from supported document formats, analyzes document structure where supported, performs OCR on scanned PDF pages when needed, stores structured records in JSONL format, generates dense embeddings, builds a FAISS vector index, and prepares a shared-ID corpus for BM25 retrieval.

## 2. Supported Document Formats

- **PDF:** text extraction, page-level processing, structure analysis, and OCR fallback for scanned pages.
- **DOCX:** paragraph extraction and heading/style analysis.
- **HTML and HTM:** heading and textual-content extraction.
- **TXT:** plain-text extraction.

## 3. Processing Pipeline

1. Discover supported documents in the input directory.
2. Load each document and extract its text.
3. Analyze document structure where supported.
4. Create structured records containing document identifiers, filenames, text, and metadata.
5. Save records to JSONL format.
6. Generate dense embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
7. Normalize embeddings and build a FAISS `IndexFlatIP` index.
8. Save the FAISS index and its metadata.
9. Assign deterministic record IDs during index construction.
10. Prepare a BM25-ready JSON corpus that preserves the same record IDs and source metadata.

## 4. Output Files

The default output directory is `data/processed/`.

- `records.jsonl` — structured records produced during ingestion.
- `faiss.index` — saved FAISS vector index.
- `faiss_metadata.json` — metadata corresponding to the FAISS index, including `record_id`.
- `bm25_corpus.json` — searchable text and source metadata prepared for lexical retrieval.

The BM25 corpus builder reads `faiss_metadata.json`. It validates record IDs, rejects duplicates and missing IDs, skips records with empty text, and preserves source information.

**Important:** the BM25 corpus builder prepares data for lexical retrieval; it does not itself calculate BM25 scores or perform BM25 search.

## 5. Running the Pipeline

Run these commands from the project root with the virtual environment activated.

Process documents and build the FAISS index:

```powershell
python -m src.ingestion.run_pipeline
```

Build the BM25-ready corpus:

```powershell
python -m src.ingestion.build_bm25_corpus
```

Search the FAISS index:

```powershell
python -m src.ingestion.search_vector_index "What is retrieval augmented generation?"
```

Run all automated tests:

```powershell
python -m pytest -v
```

## 6. Record Identifiers and Retrieval Compatibility

Each indexed record has a `record_id`. Search results also include `faiss_id`, which is the numeric position of the vector in the current FAISS index.

The persistent `record_id` is used to map records between the FAISS metadata and the BM25 corpus. The numeric `faiss_id` is index-specific and should not be treated as a persistent document identifier.

## 7. Validation Evidence

The development test suite previously passed 21 tests before the BM25 corpus tests were added. The BM25 corpus test module has also passed five tests.

A sample collection of six documents was processed into 36 records. All 36 records were indexed as 384-dimensional vectors. OCR text from a scanned PDF was verified in the saved records and retrieved through FAISS search.

The BM25 corpus was validated to contain 36 records with unique IDs matching the FAISS metadata ID set exactly, with no missing or extra IDs.

These results demonstrate functional validation on the tested collection. They do not constitute a formal retrieval-accuracy benchmark.

## 8. Scope and Limitations

This module covers ingestion, structure analysis, OCR, structured-record storage, embedding generation, FAISS indexing, and BM25 corpus preparation.

BM25 ranking, hybrid retrieval, dynamic chunking, reranking, context expansion, grounded answer generation, and formal retrieval evaluation are separate components or future integration tasks.

Complex PDF layouts and OCR recognition quality may affect extraction results and should be tested on additional documents.