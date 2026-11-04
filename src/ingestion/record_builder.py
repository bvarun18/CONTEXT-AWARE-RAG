
from pathlib import Path
from typing import Any
import re

from src.ingestion.document_loader import load_document
from src.ingestion.structure_analyzer import (
    analyze_docx_structure,
    analyze_html_structure,
    analyze_pdf_structure,
)


def build_document_records(
    file_path: str | Path,
) -> list[dict[str, Any]]:
    """
    Build structured records from a supported document.

    Each record preserves document identity, extracted text,
    source information, and available structure metadata.
    """
    path = Path(file_path)
    document = load_document(path)

    records: list[dict[str, Any]] = []
    extension = path.suffix.lower()

    if extension == ".pdf":
        pages = analyze_pdf_structure(path)
        extracted_pages = document["pages"]

        current_heading = None

        for page_index, page in enumerate(pages):
            page_start_heading = current_heading

            extracted_page = (
                extracted_pages[page_index]
                if page_index < len(extracted_pages)
                else {}
            )

            page_blocks = page["blocks"]

            # Preserve loader text, including OCR output, if the
            # structure analyzer found no usable text blocks.
            if (
                not page_blocks
                and extracted_page.get("text", "").strip()
            ):
                records.append({
                    "document_id": document["document_id"],
                    "file_name": document["file_name"],
                    "file_type": document["file_type"],
                    "source_path": document["source_path"],
                    "page_number": extracted_page.get(
                        "page", page_index + 1
                    ),
                    "section_heading": None,
                    "text": extracted_page["text"].strip(),
                    "is_heading": False,
                    "metadata": {
                        "extraction_method": extracted_page.get(
                            "extraction_method", "text"
                        ),
                        "source": "page_text_fallback",
                    },
                })

            # Process the page's text blocks.
            for block in page_blocks:
                block_text = block["text"].strip()

                # Skip arXiv running headers.
                if re.search(
                    r"arXiv:\s*\d{4}\.\d{4,5}",
                    block_text,
                    re.IGNORECASE,
                ):
                    continue

                if block["is_heading"]:
                    current_heading = block["text"]

                records.append({
                    "document_id": document["document_id"],
                    "file_name": document["file_name"],
                    "file_type": document["file_type"],
                    "source_path": document["source_path"],
                    "page_number": page["page"],
                    "section_heading": current_heading,
                    "text": block["text"],
                    "is_heading": block["is_heading"],
                    "metadata": {
                        "font_size": block["font_size"],
                        "is_bold": block["is_bold"],
                        "bbox": block["bbox"],
                        "extraction_method": extracted_page.get(
                            "extraction_method", "text"
                        ),
                    },
                })

            # Add separately structured PDF table records.
            for table in page.get("tables", []):
                table_text = table.get("text", "").strip()

                if not table_text:
                    continue

                table_bbox = table.get("bbox")
                caption_text = None
                caption_block_index = None

                # Find the nearest matching caption either above
                # or below the table. This handles floating tables.
                if table_bbox:
                    table_x0, table_y0, table_x1, table_y1 = (
                        table_bbox
                    )

                    caption_candidates = []

                    for block_index, block in enumerate(page_blocks):
                        block_text = block.get("text", "").strip()
                        block_bbox = block.get("bbox")

                        if not block_bbox:
                            continue

                        if not re.search(
                            r"\bTable\s+\d+\s*:",
                            block_text,
                            re.IGNORECASE,
                        ):
                            continue

                        bx0, by0, bx1, by1 = block_bbox

                        # Caption and table must overlap horizontally.
                        horizontal_overlap = (
                            max(bx0, table_x0)
                            < min(bx1, table_x1)
                        )

                        if not horizontal_overlap:
                            continue

                        # Calculate the vertical distance whether
                        # the caption is above or below the table.
                        if by1 <= table_y0:
                            vertical_gap = table_y0 - by1
                        elif by0 >= table_y1:
                            vertical_gap = by0 - table_y1
                        else:
                            vertical_gap = 0

                        # Ignore captions that are too far away.
                        if vertical_gap <= 100:
                            caption_candidates.append(
                                (
                                    vertical_gap,
                                    block_index,
                                    block_text,
                                )
                            )

                    if caption_candidates:
                        nearest_caption = min(
                            caption_candidates,
                            key=lambda item: item[0],
                        )

                        caption_block_index = nearest_caption[1]
                        caption_text = nearest_caption[2]

                # Associate the table with the nearest preceding
                # section heading in the analyzer's reading order.
                table_section_heading = page_start_heading

                if caption_block_index is not None:
                    preceding_headings = [
                        block
                        for block in page_blocks[
                            :caption_block_index
                        ]
                        if block.get("is_heading")
                    ]

                    if preceding_headings:
                        table_section_heading = (
                            preceding_headings[-1]["text"]
                        )

                # Include the caption in the table's searchable text.
                if caption_text:
                    table_lines = table_text.splitlines()

                    if table_lines and re.fullmatch(
                        r"Table\s+\d+",
                        table_lines[0].strip(),
                        re.IGNORECASE,
                    ):
                        table_lines[0] = caption_text
                    else:
                        table_lines.insert(0, caption_text)

                    table_text = "\n".join(table_lines)

                # Extract the table number from its caption.
                table_number = None

                if caption_text:
                    match = re.search(
                        r"\bTable\s+(\d+)\s*:",
                        caption_text,
                        re.IGNORECASE,
                    )

                    if match:
                        table_number = int(match.group(1))

                records.append({
                    "document_id": document["document_id"],
                    "file_name": document["file_name"],
                    "file_type": document["file_type"],
                    "source_path": document["source_path"],
                    "page_number": page["page"],
                    "section_heading": table_section_heading,
                    "text": table_text,
                    "is_heading": False,
                    "metadata": {
                        "source": "pdf_table",
                        "table_index": table["table_index"],
                        "table_number": table_number,
                        "table_caption": caption_text,
                        "extraction_method": "pymupdf_table",
                    },
                })

    elif extension == ".docx":
        sections = analyze_docx_structure(path)

        for section in sections:
            records.append({
                "document_id": document["document_id"],
                "file_name": document["file_name"],
                "file_type": document["file_type"],
                "source_path": document["source_path"],
                "page_number": None,
                "section_heading": section["section_heading"],
                "text": section["text"],
                "is_heading": section["is_heading"],
                "metadata": {
                    "paragraph_index": section["paragraph_index"],
                    "style": section["style"],
                },
            })

    elif extension in {".html", ".htm"}:
        sections = analyze_html_structure(path)

        for index, section in enumerate(sections):
            records.append({
                "document_id": document["document_id"],
                "file_name": document["file_name"],
                "file_type": document["file_type"],
                "source_path": document["source_path"],
                "page_number": None,
                "section_heading": section["section_heading"],
                "text": section["text"],
                "is_heading": section["is_heading"],
                "metadata": {
                    "element_index": index,
                    "tag": section["tag"],
                },
            })

    elif extension == ".txt":
        text = document["text"].strip()

        if text:
            records.append({
                "document_id": document["document_id"],
                "file_name": document["file_name"],
                "file_type": document["file_type"],
                "source_path": document["source_path"],
                "page_number": None,
                "section_heading": None,
                "text": text,
                "is_heading": False,
                "metadata": {},
            })

    else:
        raise ValueError(
            f"Unsupported file type: {extension}"
        )

    return records
