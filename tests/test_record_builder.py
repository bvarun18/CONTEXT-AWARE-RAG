
from src.ingestion.record_builder import build_document_records


def test_build_txt_records(tmp_path):
    file_path = tmp_path / "notes.txt"
    file_path.write_text(
        "Context-aware RAG preserves document context.",
        encoding="utf-8",
    )

    records = build_document_records(file_path)

    assert len(records) == 1

    record = records[0]
    assert record["document_id"] == "notes"
    assert record["file_name"] == "notes.txt"
    assert record["file_type"] == "txt"
    assert record["page_number"] is None
    assert record["text"] == (
        "Context-aware RAG preserves document context."
    )
    assert record["metadata"] == {}


def test_build_docx_records(tmp_path):
    from docx import Document

    file_path = tmp_path / "notes.docx"
    document = Document()
    document.add_heading("Introduction", level=1)
    document.add_paragraph("This is the project introduction.")
    document.save(file_path)

    records = build_document_records(file_path)

    assert any(
        record["is_heading"]
        and record["text"] == "Introduction"
        for record in records
    )
    assert any(
        record["text"] == "This is the project introduction."
        and record["section_heading"] == "Introduction"
        for record in records
    )
