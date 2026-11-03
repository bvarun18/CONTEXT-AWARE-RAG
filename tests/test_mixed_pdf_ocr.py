from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

from src.ingestion.document_loader import load_document
from src.ingestion.record_builder import build_document_records


def test_mixed_pdf_preserves_selectable_and_ocr_text(tmp_path):
    pdf_path = tmp_path / "mixed_document.pdf"

    # Create page 1 with normal selectable text.
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text(
        (72, 100),
        "SELECTABLE-PAGE-CONTENT-4821",
        fontsize=14,
    )

    # Create an image containing text for page 2.
    image = Image.new("RGB", (1200, 500), "white")
    draw = ImageDraw.Draw(image)

    font_candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ]
    font_path = next(
        (candidate for candidate in font_candidates if Path(candidate).exists()),
        None,
    )

    font = (
        ImageFont.truetype(font_path, 36)
        if font_path
        else ImageFont.load_default()
    )

    draw.text(
        (50, 100),
        "OCR-PAGE-CONTENT-7392",
        fill="black",
        font=font,
    )

    image_path = tmp_path / "scanned_page.png"
    image.save(image_path)

    # Insert the image as page 2 of the PDF.
    page = pdf.new_page()
    page.insert_image(page.rect, filename=str(image_path))
    pdf.save(pdf_path)
    pdf.close()

    # Verify the loader extracts text from both pages.
    loaded = load_document(pdf_path)

    assert len(loaded["pages"]) == 2
    assert "SELECTABLE-PAGE-CONTENT-4821" in loaded["pages"][0]["text"]
    assert "OCR-PAGE-CONTENT-7392" in loaded["pages"][1]["text"]

    # Verify both pages' text reaches the structured records.
    records = build_document_records(pdf_path)
    all_record_text = "\n".join(record["text"] for record in records)

    assert "SELECTABLE-PAGE-CONTENT-4821" in all_record_text
    assert "OCR-PAGE-CONTENT-7392" in all_record_text
