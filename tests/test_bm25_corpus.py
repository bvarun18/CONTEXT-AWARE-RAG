import json

import pytest

from src.ingestion.build_bm25_corpus import build_bm25_corpus


def test_build_bm25_corpus_preserves_ids_and_metadata(tmp_path):
    metadata_path = tmp_path / "metadata.json"
    output_path = tmp_path / "processed" / "bm25_corpus.json"

    records = [
        {
            "record_id": "rec_alpha",
            "document_id": "doc_a",
            "file_name": "a.txt",
            "file_type": "txt",
            "source_path": "a.txt",
            "page_number": None,
            "section_heading": None,
            "is_heading": False,
            "text": "Dense and lexical retrieval.",
            "metadata": {},
        },
        {
            "record_id": "rec_beta",
            "document_id": "doc_b",
            "file_name": "b.pdf",
            "file_type": "pdf",
            "source_path": "b.pdf",
            "page_number": 2,
            "section_heading": "OCR",
            "is_heading": False,
            "text": "OCR extracts text from scanned pages.",
            "metadata": {"extraction_method": "ocr"},
        },
    ]

    metadata_path.write_text(
        json.dumps(records),
        encoding="utf-8",
    )

    count = build_bm25_corpus(metadata_path, output_path)

    corpus = json.loads(output_path.read_text(encoding="utf-8"))

    assert count == 2
    assert [record["record_id"] for record in corpus] == [
        "rec_alpha",
        "rec_beta",
    ]
    assert corpus[1]["metadata"]["extraction_method"] == "ocr"
    assert all(record["text"].strip() for record in corpus)


def test_build_bm25_corpus_rejects_missing_metadata_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_bm25_corpus(
            tmp_path / "missing.json",
            tmp_path / "corpus.json",
        )


def test_build_bm25_corpus_rejects_duplicate_ids(tmp_path):
    metadata_path = tmp_path / "metadata.json"
    output_path = tmp_path / "corpus.json"

    records = [
        {"record_id": "duplicate", "text": "First passage"},
        {"record_id": "duplicate", "text": "Second passage"},
    ]

    metadata_path.write_text(
        json.dumps(records),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate record_id"):
        build_bm25_corpus(metadata_path, output_path)


def test_build_bm25_corpus_rejects_missing_ids(tmp_path):
    metadata_path = tmp_path / "metadata.json"
    output_path = tmp_path / "corpus.json"

    metadata_path.write_text(
        json.dumps([{"text": "A passage without an ID"}]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="record_id"):
        build_bm25_corpus(metadata_path, output_path)


def test_build_bm25_corpus_rejects_empty_corpus(tmp_path):
    metadata_path = tmp_path / "metadata.json"
    output_path = tmp_path / "corpus.json"

    metadata_path.write_text(
        json.dumps([{"record_id": "rec_empty", "text": "   "}]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="No non-empty records"):
        build_bm25_corpus(metadata_path, output_path)
