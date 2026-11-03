
import pytest

from src.chunking.fixed_size_chunker import fixed_size_chunk_records


def test_empty_input_returns_no_chunks():
    assert fixed_size_chunk_records([]) == []


def test_short_record_preserves_text():
    records = [
        {
            "document_id": "doc-1",
            "file_name": "sample.txt",
            "text": "This is a short test document.",
        }
    ]

    chunks = fixed_size_chunk_records(records, chunk_size=10, overlap_words=2)

    assert len(chunks) == 1
    assert chunks[0]["text"] == records[0]["text"]
    assert chunks[0]["word_count"] == 6


def test_long_record_respects_chunk_size():
    records = [
        {
            "document_id": "doc-1",
            "file_name": "sample.txt",
            "text": " ".join(f"word{i}" for i in range(25)),
        }
    ]

    chunks = fixed_size_chunk_records(records, chunk_size=10, overlap_words=2)

    assert [chunk["word_count"] for chunk in chunks] == [10, 10, 9]
    assert all(chunk["word_count"] <= 10 for chunk in chunks)


def test_adjacent_chunks_have_expected_overlap():
    records = [
        {
            "document_id": "doc-1",
            "file_name": "sample.txt",
            "text": "one two three four five six seven eight nine ten",
        }
    ]

    chunks = fixed_size_chunk_records(records, chunk_size=6, overlap_words=2)

    assert len(chunks) == 2
    assert chunks[0]["text"].split()[-2:] == ["five", "six"]
    assert chunks[1]["text"].split()[:2] == ["five", "six"]


def test_empty_text_is_skipped():
    records = [
        {"document_id": "doc-1", "file_name": "empty.txt", "text": "  "}
    ]

    assert fixed_size_chunk_records(records) == []


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        fixed_size_chunk_records([], chunk_size=0)

    with pytest.raises(ValueError):
        fixed_size_chunk_records([], chunk_size=10, overlap_words=10)
