
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

from src.ingestion.document_loader import load_document
from src.ingestion.record_builder import build_document_records


def test_scanned_pdf_ocr_reaches_records(tmp_path: Path):
    # Create an image containing text, simulating a scanned page.
    image_path = tmp_path / "scanned_page.png"
    image = Image.new("RGB", (1400, 400), "white")
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype("arial.ttf", 48)
    except OSError:
        font = ImageFont.load_default()

    expected_text = "SCANNED OCR TEST DOCUMENT"
    draw.text((50, 120), expected_text, fill="black", font=font)
    image.save(image_path)

    # Place the image into a PDF without an embedded text layer.
    pdf_path = tmp_path / "scanned.pdf"

    with pymupdf.open() as pdf:
        page = pdf.new_page(width=700, height=200)
        page.insert_image(
            page.rect,
            filename=str(image_path),
        )
        pdf.save(pdf_path)

    # Verify the document loader performs OCR.
    loaded = load_document(pdf_path)

    assert len(loaded["pages"]) == 1
    assert loaded["pages"][0]["extraction_method"] == "ocr"
    assert "SCANNED" in loaded["pages"][0]["text"].upper()

    # Verify OCR text reaches the structured records.
    records = build_document_records(pdf_path)
    combined_text = " ".join(record["text"] for record in records)

    assert "SCANNED" in combined_text.upper()
    assert any(
        record["metadata"].get("extraction_method") == "ocr"
        for record in records
    )
