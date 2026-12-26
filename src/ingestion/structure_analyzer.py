
from pathlib import Path
from typing import Any

import pymupdf
from bs4 import BeautifulSoup
from docx import Document

import re

def _extract_pdf_tables(page) -> list[dict[str, Any]]:
    """Extract PDF tables while preserving cell and line relationships."""
    from collections import defaultdict

    results = []

    try:
        finder = page.find_tables()
    except Exception:
        return results

    words = page.get_text("words")

    for table_index, table in enumerate(finder.tables):
        extracted = table.extract()

        if not extracted or not table.cells:
            continue

        # Group actual cell bounding boxes by their top coordinate.
        row_groups = defaultdict(list)

        for cell in table.cells:
            if cell is not None:
                row_groups[round(cell[1], 2)].append(cell)

        ordered_groups = sorted(row_groups.items())

        if len(ordered_groups) < 2:
            continue

        # Preserve the extracted header, including merged headings.
        headers = extracted[0]

        header_text = [
            " ".join(str(value or "").split())
            for value in headers
        ]

        output = [
            f"Table {table_index + 1}",
            "Column headings: " + " | ".join(
                f"Column {i + 1}: {value or '(merged heading)'}"
                for i, value in enumerate(header_text)
            ),
        ]

        # Process each physical data row.
        for group_number, (_, cells) in enumerate(
            ordered_groups[1:], 1
        ):
            cells = sorted(cells, key=lambda cell: cell[0])
            cell_words = []

            for column_number, cell in enumerate(cells):
                x0, y0, x1, y1 = cell
                matched = []

                for word in words:
                    wx0, wy0, wx1, wy1, word_text = word[:5]

                    if (
                        wx0 >= x0 - 1
                        and wx1 <= x1 + 1
                        and wy0 >= y0 - 1
                        and wy1 <= y1 + 1
                    ):
                        center_y = (wy0 + wy1) / 2
                        matched.append((center_y, wx0, word_text))

                cell_words.append((column_number, matched))

            # Find common text baselines across all cells.
            centers = sorted(
                center_y
                for _, matched in cell_words
                for center_y, _, _ in matched
            )

            line_centers = []

            for center in centers:
                if (
                    not line_centers
                    or abs(center - line_centers[-1]) > 2
                ):
                    line_centers.append(center)
                else:
                    line_centers[-1] = (
                        line_centers[-1] + center
                    ) / 2

                        # Reconstruct each line across the table columns.
            reconstructed_lines = []

            for center in line_centers:
                values = []

                for column_number, matched in cell_words:
                    line_words = [
                        (x, text)
                        for word_y, x, text in matched
                        if abs(word_y - center) <= 2
                    ]

                    line_words.sort(key=lambda item: item[0])

                    value = " ".join(
                        text for _, text in line_words
                    )

                    values.append(value)

                reconstructed_lines.append(values)

            # Some academic tables share metric values between
            # two adjacent model rows. For example, FEVER results
            # may appear on a separate line between two models.
            shared_column = len(cells) - 1

            for line_index, values in enumerate(
                reconstructed_lines
            ):
                if (
                    not values[0].strip()
                    and values[shared_column].strip()
                ):
                    shared_value = values[shared_column]

                    if line_index > 0:
                        previous = reconstructed_lines[
                            line_index - 1
                        ]

                        if previous[0].strip():
                            previous[shared_column] = shared_value

                    if line_index + 1 < len(reconstructed_lines):
                        following = reconstructed_lines[
                            line_index + 1
                        ]

                        if following[0].strip():
                            following[shared_column] = shared_value

            # Emit complete model rows, skipping shared-value lines.
            for line_number, values in enumerate(
                reconstructed_lines, 1
            ):
                if not values[0].strip():
                    continue

                formatted_values = [
                    f"Column {column_number + 1}: {value}"
                    for column_number, value in enumerate(values)
                ]

                output.append(
                    f"Row group {group_number}, "
                    f"line {line_number}: "
                    + " | ".join(formatted_values)
                )

        results.append({
            "table_index": table_index,
            "text": "\n".join(output),
            "bbox": tuple(table.bbox),
        })

    return results

def analyze_pdf_structure(
    file_path: str | Path,
) -> list[dict[str, Any]]:
    """Extract page-level text blocks and likely academic headings."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    academic_headings = {
        "ABSTRACT",
        "INTRODUCTION",
        "BACKGROUND",
        "RELATED WORK",
        "LITERATURE REVIEW",
        "METHODS",
        "METHODOLOGY",
        "EXPERIMENTS",
        "EXPERIMENTAL SETUP",
        "RESULTS",
        "RESULTS AND DISCUSSION",
        "DISCUSSION",
        "CONCLUSION",
        "CONCLUSIONS",
        "FUTURE WORK",
        "ACKNOWLEDGEMENTS",
        "ACKNOWLEDGMENTS",
        "REFERENCES",
        "APPENDIX",
        "APPENDICES",
    }

    def is_academic_heading(text: str) -> bool:
        normalized = " ".join(text.upper().split()).strip(" .:")

        if not normalized:
            return False

        # Reject arXiv identifiers and running page headers.
        if re.search(r"ARXIV:\s*\d{4}\.\d{4,5}", normalized):
            return False

        if re.fullmatch(r"\d+", normalized):
            return False

        if normalized in academic_headings:
            return True

        # Recognize numbered headings such as:
        # "1 Introduction" and "2.1 Models".
        if re.match(
            r"^\d+(?:\.\d+)*\.?\s+[A-Z][A-Z0-9 :,&()/\-]*$",
            normalized,
        ):
            return len(normalized) <= 100

        # Recognize Roman-numeral IEEE section headings such as:
        # "I. INTRODUCTION", "II. OVERVIEW OF RAG", "VII. DISCUSSION AND FUTURE PROSPECTS".
        if re.match(
            r"^(?:I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII)\.\s+[A-Z][A-Z0-9 :,&()/\-]*$",
            normalized,
        ):
            return len(normalized) <= 100

        # Recognize lettered subsection headings with a dot such as:
        # "A. Naive RAG", "B. Indexing Optimization".
        if re.match(
            r"^[A-Z]\.\s+[A-Z][A-Z0-9 :,&()/\-]*$",
            normalized,
        ):
            return len(normalized) <= 100

        # Recognize lettered appendix headings such as:
        # "A Implementation Details"
        # "C Training setup Details"
        # "H Retrieval Collapse".
        if re.match(
            r"^[A-I]\s+[A-Z][A-Z0-9 :,&()/\-]*$",
            normalized,
        ):
            return len(normalized) <= 100

        return False

    pages = []

    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            page_dict = page.get_text("dict")
            page_tables = _extract_pdf_tables(page)
            table_bboxes = [
                table["bbox"]
                for table in page_tables
                if table.get("bbox")
            ]
            blocks = []
            headings = []

            for block in page_dict["blocks"]:
                if "lines" not in block:
                    continue

                block_lines = []
                block_font_sizes = []
                block_is_bold = False

                for line in block["lines"]:
                    line_bbox = line.get("bbox")

                    if line_bbox:
                        line_center_x = (
                            line_bbox[0] + line_bbox[2]
                        ) / 2
                        line_center_y = (
                            line_bbox[1] + line_bbox[3]
                        ) / 2

                        inside_table = any(
                            x0 <= line_center_x <= x1
                            and y0 <= line_center_y <= y1
                            for x0, y0, x1, y1 in table_bboxes
                        )

                        if inside_table:
                            continue

                    line_text = "".join(
                        span["text"] for span in line["spans"]
                    ).strip()

                    if not line_text:
                        continue

                    block_lines.append(line_text)

                    for span in line["spans"]:
                        if span["text"].strip():
                            block_font_sizes.append(span["size"])

                            if "bold" in span["font"].lower():
                                block_is_bold = True

                if not block_lines:
                    continue

                block_text = "\n".join(block_lines)
                normalized_text = " ".join(block_text.split())
                max_font_size = max(block_font_sizes, default=0)

                # Strip trailing single-letter drop-cap line (e.g., "I. INTRODUCTION\nL").
                if len(block_lines) >= 2 and re.fullmatch(r"[A-Z]", block_lines[-1]):
                    candidate_heading = "\n".join(block_lines[:-1])
                    if is_academic_heading(candidate_heading):
                        block_text = candidate_heading
                        normalized_text = " ".join(block_text.split())

                academic_heading = is_academic_heading(block_text)

                # Large title-like blocks remain detectable, but
                # running arXiv headers are explicitly excluded.
                is_title_like = (
                    len(normalized_text) <= 150
                    and max_font_size >= 16
                    and not re.search(
                        r"ARXIV:\s*\d{4}\.\d{4,5}",
                        normalized_text,
                        re.IGNORECASE,
                    )
                )

                is_heading = academic_heading or is_title_like

                block_info = {
                    "text": block_text,
                    "bbox": block.get("bbox"),
                    "font_size": max_font_size,
                    "is_bold": block_is_bold,
                    "is_heading": is_heading,
                }

                blocks.append(block_info)

                if is_heading:
                    headings.append(block_text)

            pages.append({
    		"page": page_number,
    		"blocks": blocks,
    		"headings": headings,
    		"tables": page_tables,
	})

    return pages


def analyze_docx_structure(
    file_path: str | Path,
) -> list[dict[str, Any]]:
    """Extract paragraphs, headings, and section metadata from DOCX."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    document = Document(path)
    sections = []
    current_heading = "Document Start"
    in_table_of_contents = False

    academic_headings = {
        "ABSTRACT",
        "INTRODUCTION",
        "LITERATURE SURVEY",
        "RELATED WORK",
        "RESEARCH GAP",
        "RESEARCH GAPS",
        "OBJECTIVES",
        "METHODOLOGY",
        "PROPOSED METHODOLOGY",
        "SYSTEM ARCHITECTURE",
        "IMPLEMENTATION",
        "RESULT AND ANALYSIS",
        "RESULTS AND DISCUSSION",
        "CONCLUSION",
        "CONCLUSIONS",
        "CONCLUSION AND FUTURE SCOPE",
        "FUTURE SCOPE",
        "REFERENCES",
        "TABLE OF CONTENTS",
        "CONTENTS",
        "LIST OF FIGURES",
        "LIST OF TABLES",
        "ACKNOWLEDGEMENT",
        "ACKNOWLEDGEMENTS",
    }

    for index, paragraph in enumerate(document.paragraphs):
        text = paragraph.text.strip()

        if not text:
            continue

        style_name = paragraph.style.name if paragraph.style else ""
        normalized_style = style_name.lower()
        normalized_text = " ".join(text.upper().split())

        is_contents_heading = normalized_text.rstrip(" .:") in {
            "TABLE OF CONTENTS",
            "CONTENTS",
        }

        if is_contents_heading:
            in_table_of_contents = True

        is_word_heading = (
            normalized_style.startswith("heading")
            or normalized_style == "title"
        )

        # A real Word heading marks the end of the contents section.
        if in_table_of_contents and is_word_heading:
            in_table_of_contents = False

        is_academic_heading = (
            normalized_text.rstrip(" .:") in academic_headings
            and not in_table_of_contents
        )

        is_heading = (
            is_word_heading
            or is_contents_heading
            or is_academic_heading
        )

        if is_heading:
            current_heading = text

        sections.append({
            "paragraph_index": index,
            "text": text,
            "style": style_name,
            "is_heading": is_heading,
            "section_heading": current_heading,
        })

    return sections


def analyze_html_structure(
    file_path: str | Path,
) -> list[dict[str, Any]]:
    """Extract HTML headings and associate text with the current heading."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    html = path.read_text(
        encoding="utf-8",
        errors="replace",
    )
    soup = BeautifulSoup(html, "html.parser")

    # Remove non-content elements.
    for element in soup(["script", "style", "noscript"]):
        element.decompose()

    sections = []
    current_heading = "Document Start"

    content_tags = [
        "h1", "h2", "h3", "h4", "h5", "h6",
        "p", "li",
    ]

    for element in soup.find_all(content_tags):
        text = element.get_text(" ", strip=True)

        if not text:
            continue

        is_heading = element.name in {
            "h1", "h2", "h3", "h4", "h5", "h6"
        }

        if is_heading:
            current_heading = text

        sections.append({
            "tag": element.name,
            "text": text,
            "is_heading": is_heading,
            "section_heading": current_heading,
        })

    return sections
