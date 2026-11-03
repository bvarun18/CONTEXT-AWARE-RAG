
import pymupdf

from src.ingestion.structure_analyzer import analyze_pdf_structure


def test_analyze_pdf_structure(tmp_path):
    file_path = tmp_path / "structured.pdf"

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text(
            (72, 72),
            "RAG Project Heading",
            fontsize=20,
        )
        page.insert_text(
            (72, 120),
            "This is the body text for structure analysis.",
            fontsize=11,
        )
        document.save(file_path)

    pages = analyze_pdf_structure(file_path)

    assert len(pages) == 1
    assert pages[0]["page"] == 1
    assert "RAG Project Heading" in pages[0]["headings"]
    assert any(
        "body text" in block["text"]
        for block in pages[0]["blocks"]
    )
