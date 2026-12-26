import json

import pytest

from src.ingestion import process_upload


@pytest.mark.parametrize(
    ("original_file_name", "extension"),
    [
        ("Quarterly Results.pdf", ".pdf"),
        ("Project Plan.docx", ".docx"),
        ("Research Notes.txt", ".txt"),
        ("Web Export.html", ".html"),
    ],
)
def test_process_uploaded_document_preserves_original_filename(
    tmp_path,
    monkeypatch,
    original_file_name,
    extension,
):
    source = tmp_path / f"document{extension}"
    source.touch()
    records = [{
        "document_id": "placeholder",
        "file_name": source.name,
        "file_type": extension.lstrip("."),
        "text": "Indexed content",
    }]

    monkeypatch.setattr(
        process_upload,
        "build_document_records",
        lambda path: records,
    )

    class Chunker:
        def chunk_records(self, document_records):
            return document_records

    monkeypatch.setattr(process_upload, "DynamicChunker", Chunker)

    def build_index(records_path, index_path, metadata_path):
        indexed_records = [
            json.loads(line)
            for line in records_path.read_text(encoding="utf-8").splitlines()
        ]
        assert indexed_records[0]["file_name"] == original_file_name
        return len(indexed_records)

    monkeypatch.setattr(process_upload, "build_faiss_index", build_index)

    result = process_upload.process_uploaded_document(
        file_path=source,
        output_dir=tmp_path / "upload-id" / "index",
        original_file_name=original_file_name,
    )

    assert result["file_name"] == original_file_name
    assert records[0]["file_name"] == original_file_name
