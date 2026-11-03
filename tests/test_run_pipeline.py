
import json

from src.ingestion.process_batch import process_batch
from src.ingestion.vector_index import (
    build_faiss_index,
    search_faiss_index,
)


class FakeEmbeddingModel:
    """Deterministic embeddings for offline pipeline tests."""

    def encode(
        self,
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        import numpy as np

        vectors = []

        for text in texts:
            lowered = text.lower()

            if "retrieval" in lowered or "rag" in lowered:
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


def test_ingestion_to_faiss_search(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    (raw_dir / "rag_notes.txt").write_text(
        "RAG retrieval finds relevant information.",
        encoding="utf-8",
    )
    (raw_dir / "ocr_notes.txt").write_text(
        "OCR extracts text from scanned documents.",
        encoding="utf-8",
    )

    records_path = tmp_path / "processed" / "records.jsonl"
    index_path = tmp_path / "processed" / "faiss.index"
    metadata_path = tmp_path / "processed" / "metadata.json"

    processed, record_count, errors = process_batch(
        raw_dir,
        records_path,
    )

    assert processed == 2
    assert record_count == 2
    assert errors == []

    with records_path.open(encoding="utf-8") as file:
        saved_records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    assert len(saved_records) == 2

    monkeypatch.setattr(
        "src.ingestion.vector_index.SentenceTransformer",
        lambda *args, **kwargs: FakeEmbeddingModel(),
    )

    indexed_count = build_faiss_index(
        records_path,
        index_path,
        metadata_path,
    )

    assert indexed_count == 2
    assert index_path.is_file()
    assert metadata_path.is_file()

    results = search_faiss_index(
        query="Find RAG retrieval information",
        index_path=index_path,
        metadata_path=metadata_path,
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["document_id"] == "rag_notes"
