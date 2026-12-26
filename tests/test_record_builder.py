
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


def test_build_txt_records_detects_standalone_headings(tmp_path):
    file_path = tmp_path / "structured.txt"
    file_path.write_text(
    "RAG Basics\n\n"
    "Retrieval-Augmented Generation combines retrieval with generation.\n\n"
    "Indexing Notes\n\n"
    "A vector index stores embeddings for similarity search.\n",
    encoding="utf-8",
)
    records = build_document_records(file_path)
    headings = [r for r in records if r["is_heading"]]
    body = [r for r in records if not r["is_heading"]]
    assert [r["text"] for r in headings] == ["RAG Basics", "Indexing Notes"]
    assert body[0]["section_heading"] == "RAG Basics"
    assert body[1]["section_heading"] == "Indexing Notes"
    assert all(r["file_name"] == "structured.txt" for r in records)


def test_build_plain_txt_without_headings_preserves_one_record(tmp_path):
    file_path = tmp_path / "plain.txt"
    original = (
        "This is an ordinary paragraph. It contains multiple sentences.\\n"
        "This line continues the same paragraph."
    )
    file_path.write_text(original, encoding="utf-8")
    records = build_document_records(file_path)
    assert len(records) == 1
    assert records[0]["text"] == original
    assert records[0]["is_heading"] is False
    assert records[0]["section_heading"] is None


def test_txt_heading_detection_supports_acronyms():
    from src.ingestion.record_builder import _looks_like_txt_heading

    assert _looks_like_txt_heading("RAG Basics")
    assert _looks_like_txt_heading("OCR Overview")
    assert _looks_like_txt_heading("Indexing Notes")

    assert not _looks_like_txt_heading(
        "Context-aware RAG retrieves relevant information"
    )


def test_txt_sentence_wrapped_across_lines_is_not_heading(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text(
        "Context-aware RAG retrieves relevant information\n"
        "from documents and generates grounded answers.",
        encoding="utf-8",
    )

    from src.ingestion.record_builder import build_document_records

    records = build_document_records(file_path)

    assert not any(r["is_heading"] for r in records)
