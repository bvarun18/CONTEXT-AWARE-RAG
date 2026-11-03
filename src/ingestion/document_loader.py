
from pathlib import Path
from typing import Any

import pymupdf
from docx import Document
from bs4 import BeautifulSoup
from PIL import Image
import pytesseract


# Configure Tesseract for your Windows installation.
TESSERACT_PATH = Path(
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

if TESSERACT_PATH.exists():
    pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_PATH)


def load_pdf(path: Path) -> list[dict[str, Any]]:
    """Extract PDF text page by page, using OCR when a page has no text."""
    pages = []

    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            extraction_method = "text"

            # OCR fallback for scanned or nearly text-free pages.
            if len(text) < 20:
                pixmap = page.get_pixmap(dpi=200, alpha=False)
                image = Image.frombytes(
                    "RGB",
                    [pixmap.width, pixmap.height],
                    pixmap.samples,
                )
                ocr_text = pytesseract.image_to_string(
                    image, lang="eng"
                ).strip()

                if len(ocr_text) > len(text):
                    text = ocr_text
                    extraction_method = "ocr"

            pages.append({
                "page": page_number,
                "text": text,
                "extraction_method": extraction_method,
            })

    return pages


def load_document(file_path: str | Path) -> dict[str, Any]:
    """Load a supported document and return extracted text with metadata."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    extension = path.suffix.lower()
    pages = []

    if extension == ".pdf":
        pages = load_pdf(path)

    elif extension == ".docx":
        document = Document(path)
        text = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        )
        pages = [{"page": 1, "text": text, "extraction_method": "text"}]

    elif extension in {".html", ".htm"}:
        html = path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(html, "html.parser")

        for element in soup(["script", "style", "noscript"]):
            element.decompose()

        text = soup.get_text(separator="\n", strip=True)
        pages = [{"page": 1, "text": text, "extraction_method": "text"}]

    elif extension == ".txt":
        text = path.read_text(encoding="utf-8", errors="replace")
        pages = [{"page": 1, "text": text, "extraction_method": "text"}]

    else:
        raise ValueError(
            f"Unsupported file type: {extension}. "
            "Supported types: PDF, DOCX, HTML, TXT."
        )

    return {
        "document_id": path.stem,
        "file_name": path.name,
        "file_type": extension.lstrip("."),
        "source_path": str(path.resolve()),
        "pages": pages,
        "text": "\n\n".join(page["text"] for page in pages),
    }
