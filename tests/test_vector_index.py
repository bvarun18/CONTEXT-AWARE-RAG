
import json

import faiss
import numpy as np
import pytest

from src.ingestion.vector_index import (
    build_faiss_index,
    load_jsonl_records,
    search_faiss_index,
)


class FakeEmbeddingModel:
    """Small deterministic model for testing without downloading weights."""

    def encode(
        self,
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        vectors = []

        for text in texts:
            lowered = text.lower()

            if "rag" in lowered or "retrieval" in lowered:
                vector = [1.0, 0.0, 0.0]
            elif "ocr" in lowered or "scanned" in lowered:
                vector = [0.0, 1.0, 0.0]
            else:
                vector = [0.0, 0.0, 1.0]

            vectors.append(vector)

        result = np.asarray(vectors, dtype=np.float32)

        if normalize_embeddings:
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            result = result / norms

        return result


def test_build_and_search_faiss_index(tmp_path, monkeypatch):
    records_path = tmp_path / "records.jsonl"
    index_path = tmp_path / "faiss.index"
    metadata_path = tmp_path / "metadata.json"

    records = [
        {
            "document_id": "rag_notes",
            "file_name": "rag.txt",
            "text": "RAG retrieval finds relevant documents.",
        },
        {
            "document_id": "ocr_notes",
            "file_name": "ocr.txt",
            "text": "OCR reads text from scanned pages.",
        },
    ]

    with records_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")

    monkeypatch.setattr(
        "src.ingestion.vector_index.SentenceTransformer",
        lambda *args, **kwargs: FakeEmbeddingModel(),
    )

    count = build_faiss_index(
        records_path,
        index_path,
        metadata_path,
    )

    assert count == 2
    assert index_path.is_file()
    assert metadata_path.is_file()

    index = faiss.read_index(str(index_path))
    assert index.ntotal == 2

    results = search_faiss_index(
        query="Find relevant RAG retrieval information",
        index_path=index_path,
        metadata_path=metadata_path,
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["document_id"] == "rag_notes"
    assert results[0]["faiss_score"] == pytest.approx(1.0)
    assert results[0]["faiss_id"] == 0


def test_load_jsonl_records_ignores_empty_text(tmp_path):
    records_path = tmp_path / "records.jsonl"
    records_path.write_text(
        '{"document_id":"one","text":"Useful text"}\n'
        '{"document_id":"two","text":"   "}\n'
        '{"document_id":"three","text":""}\n',
        encoding="utf-8",
    )

    records = load_jsonl_records(records_path)

    assert len(records) == 1
    assert records[0]["document_id"] == "one"


def test_build_index_rejects_empty_records(tmp_path):
    records_path = tmp_path / "records.jsonl"
    records_path.write_text(
        '{"document_id":"empty","text":"   "}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="No non-empty"):
        build_faiss_index(
            records_path,
            tmp_path / "faiss.index",
            tmp_path / "metadata.json",
        )
