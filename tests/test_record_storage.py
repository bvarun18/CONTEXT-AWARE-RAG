
from src.ingestion.record_storage import (
    load_records_jsonl,
    save_records_jsonl,
)


def test_save_and_load_jsonl(tmp_path):
    records = [
        {
            "document_id": "notes",
            "text": "Context-aware RAG preserves context.",
            "page_number": None,
            "metadata": {},
        },
        {
            "document_id": "report",
            "text": "Document retrieval test.",
            "page_number": 2,
            "metadata": {"section": "Introduction"},
        },
    ]

    output_path = tmp_path / "processed" / "records.jsonl"

    saved_path = save_records_jsonl(records, output_path)
    loaded_records = load_records_jsonl(saved_path)

    assert saved_path.is_file()
    assert loaded_records == records
    assert len(loaded_records) == 2


def test_load_missing_jsonl(tmp_path):
    missing_path = tmp_path / "missing.jsonl"

    try:
        load_records_jsonl(missing_path)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Expected FileNotFoundError")
