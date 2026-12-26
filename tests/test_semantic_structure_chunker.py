import numpy as np
import pytest

from src.chunking.semantic_structure_chunker import (
    SemanticStructureChunker,
    SemanticStructureConfig,
)


class FakeEncoder:
    """Deterministic two-topic encoder for unit tests."""

    def encode(self, texts, **kwargs):
        vectors = []
        for text in texts:
            lowered = text.lower()
            if any(word in lowered for word in ("network", "router", "packet")):
                vectors.append([1.0, 0.0])
            elif any(word in lowered for word in ("plant", "leaf", "disease")):
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.7, 0.7])
        values = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        return values / norms


def record(text, document="doc1", heading="Introduction", is_heading=False):
    return {
        "document_id": document,
        "file_name": f"{document}.pdf",
        "file_type": "pdf",
        "source_path": f"{document}.pdf",
        "page_number": 1,
        "section_heading": heading,
        "text": text,
        "is_heading": is_heading,
        "metadata": {},
    }


def make_chunker(**kwargs):
    config = SemanticStructureConfig(**kwargs)
    return SemanticStructureChunker(config, encoder=FakeEncoder())


def test_empty_records_return_empty_list():
    assert make_chunker().chunk_records([]) == []


def test_short_text_is_preserved():
    text = "Network routing forwards packets between networks."
    chunks = make_chunker().chunk_records([record(text)])
    assert len(chunks) == 1
    assert text in chunks[0]["text"]
    assert chunks[0]["context_text"] == chunks[0]["text"]
    assert chunks[0]["metadata"]["chunking_method"] == "semantic_structure"


def test_heading_change_creates_boundary():
    records = [
        record("Network routing forwards packets.", heading="Routing"),
        record("Plant leaves show disease symptoms.", heading="Plant Analysis"),
    ]
    chunks = make_chunker(min_words=2, target_words=5, max_words=8).chunk_records(records)
    assert len(chunks) == 2
    assert chunks[0]["section_heading"] == "Routing"
    assert chunks[1]["section_heading"] == "Plant Analysis"


def test_document_change_never_mixes_documents():
    records = [
        record("Network routing forwards packets.", document="doc1"),
        record("Plant leaves show disease symptoms.", document="doc2"),
    ]
    chunks = make_chunker().chunk_records(records)
    assert {chunk["document_id"] for chunk in chunks} == {"doc1", "doc2"}
    assert all(
        not ("Network routing" in chunk["text"] and "Plant leaves" in chunk["text"])
        for chunk in chunks
    )


def test_heading_records_are_not_added_to_chunk_text():
    records = [
        record("Methods", heading="Methods", is_heading=True),
        record("Network routing forwards packets.", heading="Methods"),
    ]
    chunks = make_chunker().chunk_records(records)
    assert len(chunks) == 1
    assert "Methods\n\nNetwork" not in chunks[0]["text"]
    assert chunks[0]["section_heading"] == "Methods"


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        SemanticStructureConfig(min_words=100, target_words=50)
    with pytest.raises(ValueError):
        SemanticStructureConfig(similarity_threshold=1.5)


def test_long_content_respects_maximum_chunk_size():
    text = " ".join(
        f"Network routing forwards packet number {index}."
        for index in range(35)
    )
    chunks = make_chunker(
        min_words=20, target_words=40, max_words=50,
        similarity_threshold=0.1,
    ).chunk_records([record(text)])
    assert len(chunks) > 1
    assert all(chunk["word_count"] <= 50 for chunk in chunks)


def test_chunk_ids_are_unique():
    records = [
        record("Network routing forwards packets.", heading="A"),
        record("Plant leaves show disease symptoms.", heading="B"),
    ]
    chunks = make_chunker(min_words=2, target_words=5, max_words=8).chunk_records(records)
    ids = [chunk["chunk_id"] for chunk in chunks]
    assert len(ids) == len(set(ids))
