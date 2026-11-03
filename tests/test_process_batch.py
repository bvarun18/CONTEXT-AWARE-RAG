
import json
from pathlib import Path

from src.ingestion.process_batch import process_batch


def test_batch_processes_supported_documents(tmp_path: Path):
    input_dir = tmp_path / "raw"
    input_dir.mkdir()

    (input_dir / "first.txt").write_text(
        "First document for RAG.",
        encoding="utf-8",
    )
    (input_dir / "second.txt").write_text(
        "Second document for RAG.",
        encoding="utf-8",
    )
    (input_dir / "ignore.csv").write_text(
        "col1,col2",
        encoding="utf-8",
    )

    output_file = tmp_path / "processed" / "records.jsonl"

    processed, record_count, errors = process_batch(
        input_dir,
        output_file,
    )

    assert processed == 2
    assert record_count == 2
    assert errors == []
    assert output_file.is_file()

    with output_file.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]

    assert len(records) == 2
    assert {record["document_id"] for record in records} == {
        "first",
        "second",
    }


def test_batch_rejects_missing_directory(tmp_path: Path):
    missing_dir = tmp_path / "does_not_exist"
    output_file = tmp_path / "records.jsonl"

    try:
        process_batch(missing_dir, output_file)
    except NotADirectoryError:
        pass
    else:
        raise AssertionError("Expected NotADirectoryError")
