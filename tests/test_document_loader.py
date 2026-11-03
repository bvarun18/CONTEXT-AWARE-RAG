
from pathlib import Path

import pymupdf
from bs4 import BeautifulSoup
from docx import Document

from src.ingestion.document_loader import load_document


def test_load_txt(tmp_path: Path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello from TXT.", encoding="utf-8")

    result = load_document(file_path)

    assert result["text"] == "Hello from TXT."
    assert result["file_type"] == "txt"


def test_load_html(tmp_path: Path):
    file_path = tmp_path / "sample.html"
    file_path.write_text(
        "<html><body><h1>RAG</h1>"
        "<p>Document retrieval.</p></body></html>",
        encoding="utf-8",
    )

    result = load_document(file_path)

    assert "RAG" in result["text"]
    assert "Document retrieval." in result["text"]
    assert result["file_type"] == "html"


def test_load_docx(tmp_path: Path):
    file_path = tmp_path / "sample.docx"

    document = Document()
    document.add_heading("RAG Project", level=1)
    document.add_paragraph("Document ingestion test.")
    document.save(file_path)

    result = load_document(file_path)

    assert "RAG Project" in result["text"]
    assert "Document ingestion test." in result["text"]
    assert result["file_type"] == "docx"


def test_load_pdf(tmp_path: Path):
    file_path = tmp_path / "sample.pdf"

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "PDF extraction test.")
        document.save(file_path)

    result = load_document(file_path)

    assert "PDF extraction test." in result["text"]
    assert result["file_type"] == "pdf"


def test_missing_file():
    try:
        load_document("missing_sample.txt")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Expected FileNotFoundError")


def test_unsupported_extension(tmp_path: Path):
    file_path = tmp_path / "sample.csv"
    file_path.write_text("a,b", encoding="utf-8")

    try:
        load_document(file_path)
    except ValueError as error:
        assert "Unsupported file type" in str(error)
    else:
        raise AssertionError("Expected ValueError")
