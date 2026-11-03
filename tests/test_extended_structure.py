
from docx import Document

from src.ingestion.structure_analyzer import (
    analyze_docx_structure,
    analyze_html_structure,
)


def test_analyze_docx_structure(tmp_path):
    path = tmp_path / "sample.docx"

    document = Document()
    document.add_heading("Introduction", level=1)
    document.add_paragraph("This is introductory text.")
    document.add_heading("Methodology", level=2)
    document.add_paragraph("This describes the method.")
    document.save(path)

    result = analyze_docx_structure(path)

    assert any(
        item["text"] == "Introduction" and item["is_heading"]
        for item in result
    )
    assert any(
        item["text"] == "This is introductory text."
        and item["section_heading"] == "Introduction"
        for item in result
    )
    assert any(
        item["text"] == "This describes the method."
        and item["section_heading"] == "Methodology"
        for item in result
    )


def test_analyze_html_structure(tmp_path):
    path = tmp_path / "sample.html"
    path.write_text(
        "<html><body>"
        "<h1>Introduction</h1>"
        "<p>Introductory content.</p>"
        "<h2>Methodology</h2>"
        "<p>Method content.</p>"
        "</body></html>",
        encoding="utf-8",
    )

    result = analyze_html_structure(path)

    assert any(
        item["text"] == "Introduction" and item["is_heading"]
        for item in result
    )
    assert any(
        item["text"] == "Introductory content."
        and item["section_heading"] == "Introduction"
        for item in result
    )
    assert any(
        item["text"] == "Method content."
        and item["section_heading"] == "Methodology"
        for item in result
    )
