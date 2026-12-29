"""Structure-aware dynamic chunking for JSONL document records."""



from __future__ import annotations



import hashlib

import json

import re

from dataclasses import asdict, dataclass, replace

from pathlib import Path

from typing import Any



@dataclass

class ChunkingConfig:

    """Configuration for dynamic chunk creation.



    Word counts are a lightweight size estimate, not exact model-token counts.

    """



    target_words: int = 180

    min_words: int = 60

    max_words: int = 260

    overlap_words: int = 30

    split_long_sentences: bool = True

    coherence_threshold: float = 0.08

    filter_noise_artifacts: bool = True

    merge_section_intros: bool = True

    split_large_tables: bool = True

    include_context_prefix: bool = True



    def __post_init__(self) -> None:

        if self.min_words < 1:

            raise ValueError("min_words must be at least 1.")

        if self.target_words < self.min_words:

            raise ValueError("target_words must be >= min_words.")

        if self.max_words < self.target_words:

            raise ValueError("max_words must be >= target_words.")

        if self.overlap_words < 0:

            raise ValueError("overlap_words cannot be negative.")

        if self.overlap_words >= self.max_words:

            raise ValueError("overlap_words must be smaller than max_words.")

        if not 0.0 <= self.coherence_threshold <= 1.0:

            raise ValueError("coherence_threshold must be between 0.0 and 1.0.")





@dataclass

class TextUnit:

    """A small piece of text with source information."""



    text: str

    document_id: str

    file_name: str

    file_type: str

    source_path: str

    page_number: Any

    section_heading: str | None

    parent_record_id: str

    unit_index: int

    metadata: dict[str, Any]





class DynamicChunker:

    """Convert structured document records into context-rich chunks."""



    def __init__(self, config: ChunkingConfig | None = None) -> None:

        self.config = config or ChunkingConfig()



    @staticmethod

    def _stable_id(value: str, prefix: str) -> str:

        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]

        return f"{prefix}_{digest}"



    @staticmethod
    def _clean_heading(heading: str | None) -> str | None:
        """Collapse PDF line breaks and extra whitespace in section headings."""
        if not heading:
            return None
        cleaned = " ".join(str(heading).split()).strip()
        return cleaned or None

    @staticmethod
    def _is_noise_artifact(text: str, file_type: str, is_table: bool) -> bool:
        """Filter standalone PDF page numbers and bare running headers."""
        if is_table or file_type.lower() != "pdf":
            return False
        stripped = " ".join(text.split()).strip()
        if not stripped:
            return True
        if re.fullmatch(r"\d{1,4}", stripped):
            return True
        if re.fullmatch(
            r"(?:preprint\.?|draft\.?|under\s+review\.?|published\s+as\s+a\s+conference\s+paper.*)",
            stripped,
            re.I,
        ):
            return True
        return False

    @staticmethod
    def _content_tokens(text: str) -> set[str]:
        stop = {
            "the", "and", "for", "with", "that", "this", "from", "are", "was",
            "were", "have", "has", "had", "not", "but", "can", "will", "into",
            "our", "their", "its", "they", "which", "when", "where", "than",
            "then", "also", "such", "more", "most", "using", "used", "use",
            "been", "being", "about", "each", "both", "between", "through",
        }
        return {
            tok for tok in re.findall(r"[a-z0-9]+", text.casefold())
            if len(tok) >= 3 and tok not in stop
        }

    def _adjacent_coherence(self, left_text: str, right_text: str) -> float:
        """Lightweight lexical Jaccard coherence between adjacent text units."""
        a = self._content_tokens(left_text)
        b = self._content_tokens(right_text)
        if not a or not b:
            return 1.0
        return len(a & b) / len(a | b)

    @staticmethod
    def _is_parent_heading(parent: str | None, child: str | None) -> bool:
        """Return True when a numbered section heading is a parent of the next subsection."""
        if not parent or not child or parent == child:
            return False
        p_match = re.match(r"^(\d+(?:\.\d+)*)\b", parent.strip())
        c_match = re.match(r"^(\d+(?:\.\d+)+)\b", child.strip())
        if not p_match or not c_match:
            return False
        return c_match.group(1).startswith(p_match.group(1) + ".")

    def _split_table_text(self, text: str) -> list[str]:
        """Split oversized table records along row boundaries while preserving headers."""
        text = text.strip()
        if not text:
            return []
        if not self.config.split_large_tables or self._word_count(text) <= self.config.max_words:
            return [text]

        lines = [line.rstrip() for line in text.splitlines() if line.strip()]
        if len(lines) <= 2:
            words = text.split()
            return [
                " ".join(words[i:i + self.config.max_words])
                for i in range(0, len(words), self.config.max_words)
            ]

        header_lines: list[str] = []
        body_start = 0
        for idx, line in enumerate(lines[:2]):
            if self._word_count(" ".join(header_lines + [line])) <= min(80, self.config.max_words // 3):
                header_lines.append(line)
                body_start = idx + 1
            else:
                break
        header = "\n".join(header_lines).strip()
        header_words = self._word_count(header) if header else 0
        body_lines = lines[body_start:] or lines

        parts: list[str] = []
        current: list[str] = []
        current_words = header_words
        for line in body_lines:
            lw = self._word_count(line)
            if current and current_words + lw > self.config.max_words:
                block = (header + "\n" if header else "") + "\n".join(current)
                parts.append(block.strip())
                current = []
                current_words = header_words
            if lw > max(1, self.config.max_words - header_words):
                if current:
                    block = (header + "\n" if header else "") + "\n".join(current)
                    parts.append(block.strip())
                    current = []
                    current_words = header_words
                words = line.split()
                step = max(20, self.config.max_words - header_words)
                for start in range(0, len(words), step):
                    piece = " ".join(words[start:start + step])
                    parts.append(((header + "\n" if header else "") + piece).strip())
                continue
            current.append(line)
            current_words += lw
        if current:
            block = (header + "\n" if header else "") + "\n".join(current)
            parts.append(block.strip())
        return parts or [text]

    @staticmethod

    def _word_count(text: str) -> int:

        return len(re.findall(r"\b[\w'-]+\b", text, flags=re.UNICODE))



    @staticmethod

    def _looks_like_heading(text: str) -> bool:

        """Heuristic for headings in plain-text files without structure metadata."""

        text = text.strip()

        if not text or len(text) > 90:

            return False

        if "\n" in text or re.search(r"[.!?]$", text):

            return False

        if len(text.split()) > 10:

            return False



        words = text.split()

        if len(words) == 1:

            return text[0].isupper()



        capitalized = sum(

            1 for word in words if word[:1].isupper() or word.isupper()

        )

        return capitalized / len(words) >= 0.5



    @staticmethod

    def _split_paragraphs(text: str) -> list[str]:

        return [

            part.strip()

            for part in re.split(r"\n\s*\n+", text.strip())

            if part.strip()

        ]



    def _split_long_text(self, text: str) -> list[str]:

        """Split oversized paragraphs into sentence-sized units.



        Keeping sentences as units lets the chunk builder choose boundaries near

        target_words and apply overlap. Packing each paragraph into max-sized

        units here would leave no room for overlap when a unit is already near

        max_words.

        """

        text = text.strip()

        if not text:

            return []

        if self._word_count(text) <= self.config.max_words:

            return [text]



        if self.config.split_long_sentences:

            sentences = [

                part.strip()

                for part in re.split(r"(?<=[.!?])\s+", text)

                if part.strip()

            ]

        else:

            sentences = [text]



        result: list[str] = []

        for sentence in sentences:

            if self._word_count(sentence) <= self.config.max_words:

                result.append(sentence)

                continue



            # A single sentence can itself exceed the configured maximum.

            words = sentence.split()

            for start in range(0, len(words), self.config.max_words):

                result.append(

                    " ".join(words[start:start + self.config.max_words])

                )



        return result



    def _record_to_units(

        self,

        record: dict[str, Any],

        record_index: int,

        current_heading: str | None,

    ) -> tuple[list[TextUnit], str | None, bool]:

        """Turn one source record into units; return units and active heading."""

        text = str(record.get("text") or "").strip()

        if not text:

            return [], current_heading, False



        document_id = str(

            record.get("document_id") or record.get("file_name") or "unknown"

        )

        file_name = str(record.get("file_name") or "unknown")

        file_type = str(

            record.get("file_type") or Path(file_name).suffix.lstrip(".")

        )

        source_path = str(record.get("source_path") or "")

        page_number = record.get("page_number")

        metadata = record.get("metadata") or {}



        parent_material = json.dumps(

            {

                "document_id": document_id,

                "file_name": file_name,

                "record_index": record_index,

                "text": text,

            },

            ensure_ascii=False,

            sort_keys=True,

        )

        parent_record_id = str(

            record.get("record_id") or self._stable_id(parent_material, "record")

        )



        is_heading = bool(record.get("is_heading", False))

        section_heading = record.get("section_heading")



        if is_heading:

            return [], text, True



        if section_heading:

            current_heading = self._clean_heading(str(section_heading))



        paragraphs = self._split_paragraphs(text) or [text]



        # Some plain-text records contain a heading and its body on separate

        # lines even though the ingestion stage stored them as one record.

        if file_type.lower() == "txt" and not section_heading:

            expanded_paragraphs: list[str] = []



            for paragraph in paragraphs:

                lines = [

                    line.strip()

                    for line in paragraph.splitlines()

                    if line.strip()

                ]

                content_lines: list[str] = []



                for line in lines:

                    if self._looks_like_heading(line):

                        if content_lines:

                            expanded_paragraphs.append(" ".join(content_lines))

                            content_lines = []

                        expanded_paragraphs.append(line)

                    else:

                        content_lines.append(line)



                if content_lines:

                    expanded_paragraphs.append(" ".join(content_lines))



            paragraphs = expanded_paragraphs or paragraphs



        units: list[TextUnit] = []

        unit_index = 0



        for paragraph in paragraphs:

            paragraph = paragraph.strip()

            if not paragraph:

                continue



            if (

                file_type.lower() == "txt"

                and not section_heading

                and self._looks_like_heading(paragraph)

            ):

                current_heading = paragraph

                continue



            pieces = (
                self._split_table_text(paragraph)
                if metadata.get("source") == "pdf_table"
                else self._split_long_text(paragraph)
            )
            for piece in pieces:

                units.append(

                    TextUnit(

                        text=piece,

                        document_id=document_id,

                        file_name=file_name,

                        file_type=file_type,

                        source_path=source_path,

                        page_number=page_number,

                        section_heading=(

                            str(current_heading) if current_heading else None

                        ),

                        parent_record_id=parent_record_id,

                        unit_index=unit_index,

                        metadata=dict(metadata),

                    )

                )

                unit_index += 1



        return units, current_heading, False



    def _select_overlap(

        self,

        previous_units: list[TextUnit],

        section_heading: str | None,

    ) -> list[TextUnit]:

        """Select a suffix of the previous chunk as overlap for the next chunk.



        Whole trailing units are reused when possible. If the last unit is

        larger than the overlap budget, its trailing words are used instead.

        Overlap never crosses section boundaries.

        """

        budget = self.config.overlap_words

        if budget <= 0:

            return []



        selected_reversed: list[TextUnit] = []

        used_words = 0



        for unit in reversed(previous_units):

            if unit.section_heading != section_heading:

                break



            words = unit.text.split()

            remaining = budget - used_words

            if remaining <= 0:

                break



            if len(words) <= remaining:

                selected_reversed.append(unit)

                used_words += len(words)

            else:

                tail = " ".join(words[-remaining:])

                selected_reversed.append(replace(unit, text=tail))

                used_words += self._word_count(tail)

                break



        return list(reversed(selected_reversed))



    def chunk_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Create chunks in document order without crossing document/section boundaries."""

        document_titles: dict[str, str] = {}
        title_record_indices: set[int] = set()
        title_heading_parts: dict[str, set[str]] = {}
        seen_documents: set[str] = set()

        # Infer document titles. PDF titles may span consecutive large-font
        # heading blocks on the first page.
        for index, record in enumerate(records):
            doc_id = str(
                record.get("document_id")
                or record.get("file_name")
                or "unknown"
            )

            if doc_id in seen_documents:
                continue

            seen_documents.add(doc_id)

            title_text = str(record.get("text") or "").strip()
            if not title_text:
                continue

            file_type = str(
                record.get("file_type")
                or Path(str(record.get("file_name") or "")).suffix.lstrip(".")
            ).lower()

            if file_type == "pdf":
                metadata = record.get("metadata") or {}

                # A PDF title is expected to be a large-font heading.
                if (
                    not record.get("is_heading", False)
                    or metadata.get("font_size", 0) < 16
                ):
                    continue

                title_parts = [title_text]
                title_indices = [index]

                for next_index in range(index + 1, len(records)):
                    next_record = records[next_index]
                    next_doc_id = str(
                        next_record.get("document_id")
                        or next_record.get("file_name")
                        or "unknown"
                    )

                    if next_doc_id != doc_id:
                        break

                    next_metadata = next_record.get("metadata") or {}

                    if (
                        next_record.get("page_number") != record.get("page_number")
                        or not next_record.get("is_heading", False)
                        or next_metadata.get("font_size", 0) < 16
                    ):
                        break

                    next_text = str(next_record.get("text") or "").strip()
                    if not next_text:
                        break

                    title_parts.append(next_text)
                    title_indices.append(next_index)

                document_titles[doc_id] = " ".join(title_parts)
                title_heading_parts[doc_id] = {
                    part.casefold() for part in title_parts
                }
                title_record_indices.update(title_indices)

            else:
                title_words = title_text.split()
                is_title_like = (
                    len(title_words) <= 10
                    and not re.search(r"[.!?]$", title_text)
                    and (
                        bool(record.get("is_heading", False))
                        or (
                            bool(record.get("section_heading"))
                            and title_text.casefold()
                            == str(record.get("section_heading")).strip().casefold()
                        )
                        or len(title_words) <= 6
                    )
                )

                if is_title_like:
                    document_titles[doc_id] = title_text

        chunks: list[dict[str, Any]] = []
        active_document: str | None = None
        current_heading: str | None = None
        pending: list[TextUnit] = []

        def pending_text() -> str:
            return "\n\n".join(unit.text for unit in pending).strip()

        def flush_pending() -> None:
            nonlocal pending

            if not pending:
                return

            content = pending_text()
            if not content:
                pending = []
                return

            first = pending[0]
            last = pending[-1]

            parent_ids = list(
                dict.fromkeys(unit.parent_record_id for unit in pending)
            )

            pages = list(
                dict.fromkeys(
                    unit.page_number
                    for unit in pending
                    if unit.page_number is not None
                )
            )

            headings = list(
                dict.fromkeys(
                    unit.section_heading
                    for unit in pending
                    if unit.section_heading
                )
            )

            chunk_number = len(chunks)
            chunk_material = json.dumps(
                {
                    "document_id": first.document_id,
                    "chunk_number": chunk_number,
                    "text": content,
                    "parent_record_ids": parent_ids,
                },
                ensure_ascii=False,
                sort_keys=True,
            )

            chunk_id = self._stable_id(chunk_material, "chunk")
            section_heading = self._clean_heading(headings[-1] if headings else None)
            clean_headings = [h for h in (self._clean_heading(x) for x in headings) if h]
            document_title = self._clean_heading(document_titles.get(first.document_id))

            context_parts: list[str] = []

            if self.config.include_context_prefix:
                if document_title:
                    context_parts.append(f"Document: {document_title}")

                if (
                    section_heading
                    and (
                        not document_title
                        or section_heading.casefold() != document_title.casefold()
                    )
                ):
                    context_parts.append(f"Section: {section_heading}")

            context_parts.append(content)
            context_text = "\n\n".join(context_parts)

            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": first.document_id,
                    "file_name": first.file_name,
                    "file_type": first.file_type,
                    "source_path": first.source_path,
                    "page_number": pages[0] if len(pages) == 1 else None,
                    "page_numbers": pages,
                    "section_heading": section_heading,
                    "section_headings": list(dict.fromkeys(clean_headings)),
                    "text": content,
                    "context_text": context_text,
                    "word_count": self._word_count(content),
                    "chunk_index": chunk_number,
                    "parent_record_ids": parent_ids,
                    "metadata": {
                        "source_metadata": first.metadata,
                        "chunking_config": asdict(self.config),
                        "start_unit_index": first.unit_index,
                        "end_unit_index": last.unit_index,
                        "overlap_words": self.config.overlap_words,
                    },
                }
            )

            pending = []

        for record_index, original_record in enumerate(records):
            document_id = str(
                original_record.get("document_id")
                or original_record.get("file_name")
                or "unknown"
            )

            if active_document is not None and document_id != active_document:
                flush_pending()
                current_heading = None

            active_document = document_id

            text = str(original_record.get("text") or "").strip()
            if not text:
                continue

            # Title blocks are stored as document metadata, not chunk content
            # or research section headings.
            if record_index in title_record_indices:
                continue

            record = original_record

            file_type = str(
                record.get("file_type")
                or Path(str(record.get("file_name") or "")).suffix.lstrip(".")
            ).lower()

            # PDF author/affiliation records can inherit the final title line
            # as their section heading from the ingestion stage. Clear it.
            if (
                file_type == "pdf"
                and record.get("section_heading")
                and str(record["section_heading"]).casefold()
                in title_heading_parts.get(document_id, set())
            ):
                record = dict(record)
                record["section_heading"] = None

            if bool(record.get("is_heading", False)):
                flush_pending()
                current_heading = self._clean_heading(text)
                continue
            # Respect explicit boundaries supplied by document ingestion.
            record_metadata = record.get("metadata") or {}

            if (
                isinstance(record_metadata, dict)
                and record_metadata.get("chunk_boundary_before", False)
            ):
                flush_pending()
            is_table_record = (
                (record.get("metadata") or {}).get("source") == "pdf_table"
            )
            if self.config.filter_noise_artifacts and self._is_noise_artifact(
                text, file_type, is_table_record
            ):
                continue
            # Keep table records separate from surrounding paragraph chunks.
            if is_table_record:
                flush_pending()

            units, current_heading, _ = self._record_to_units(
                record, record_index, current_heading
            )
            for unit in units:   
                pending_heading = (
                    pending[-1].section_heading if pending else None
                )

                if pending and unit.section_heading != pending_heading:
                    flush_pending()

                # Flush at the next unit after reaching the target, or when
                # lexical coherence drops sharply past 75% of target_words.
                pending_wc = self._word_count(pending_text()) if pending else 0
                low_coherence_split = (
                    pending
                    and not is_table_record
                    and pending_wc >= max(self.config.min_words, int(self.config.target_words * 0.75))
                    and self.config.coherence_threshold > 0
                    and self._adjacent_coherence(pending[-1].text, unit.text) < self.config.coherence_threshold
                )
                if (
                    pending
                    and (pending_wc >= self.config.target_words or low_coherence_split)
                ):
                    previous = pending[:]
                    flush_pending()
                    pending = (
                        []
                        if is_table_record
                        else self._select_overlap(previous, unit.section_heading)
                    )

                candidate = "\n\n".join(
                    item.text for item in pending + [unit]
                ).strip()

                if pending and self._word_count(candidate) > self.config.max_words:
                    previous = pending[:]
                    flush_pending()
                    pending = (
                        []
                        if is_table_record
                        else self._select_overlap(previous, unit.section_heading)
                    )

                    candidate = "\n\n".join(
                        item.text for item in pending + [unit]
                    ).strip()

                    if self._word_count(candidate) > self.config.max_words:
                        pending = []

                pending.append(unit)

            # Finish the table chunk before processing the next record.
            if is_table_record:
                flush_pending()

        flush_pending()

        # Merge undersized parent-section intro chunks forward into their first
        # subsection chunk so short lead-in sentences keep the context they introduce.
        if self.config.merge_section_intros and len(chunks) > 1:
            merged: list[dict[str, Any]] = []
            idx = 0
            while idx < len(chunks):
                cur = chunks[idx]
                if idx + 1 < len(chunks):
                    nxt = chunks[idx + 1]
                    cur_is_table = (cur.get("metadata") or {}).get("source_metadata", {}).get("source") == "pdf_table"
                    nxt_is_table = (nxt.get("metadata") or {}).get("source_metadata", {}).get("source") == "pdf_table"
                    cur_intro_like = (
                        self._is_parent_heading(cur.get("section_heading"), nxt.get("section_heading"))
                        or bool(re.search(r"(?:\bin this section|\bhere,\s*we\s+describe|:\s*$)", cur["text"].strip(), re.I))
                    )
                    if (
                        cur["document_id"] == nxt["document_id"]
                        and not cur_is_table
                        and not nxt_is_table
                        and cur["word_count"] < min(45, self.config.min_words)
                        and cur_intro_like
                        and cur["word_count"] + nxt["word_count"] <= self.config.max_words
                    ):
                        combined_text = f"{cur['text']}\n\n{nxt['text']}".strip()
                        combined_pages = list(dict.fromkeys((cur.get("page_numbers") or []) + (nxt.get("page_numbers") or [])))
                        combined_headings = list(dict.fromkeys((cur.get("section_headings") or []) + (nxt.get("section_headings") or [])))
                        combined_parents = list(dict.fromkeys((cur.get("parent_record_ids") or []) + (nxt.get("parent_record_ids") or [])))
                        nxt_copy = dict(nxt)
                        nxt_copy["text"] = combined_text
                        nxt_copy["word_count"] = self._word_count(combined_text)
                        nxt_copy["page_numbers"] = combined_pages
                        nxt_copy["page_number"] = combined_pages[0] if len(combined_pages) == 1 else None
                        nxt_copy["section_headings"] = combined_headings
                        nxt_copy["parent_record_ids"] = combined_parents
                        doc_title = self._clean_heading(document_titles.get(nxt_copy["document_id"]))
                        sec_head = nxt_copy.get("section_heading")
                        ctx_parts: list[str] = []
                        if self.config.include_context_prefix:
                            if doc_title:
                                ctx_parts.append(f"Document: {doc_title}")
                            if sec_head and (not doc_title or sec_head.casefold() != doc_title.casefold()):
                                ctx_parts.append(f"Section: {sec_head}")
                        ctx_parts.append(combined_text)
                        nxt_copy["context_text"] = "\n\n".join(ctx_parts)
                        chunks[idx + 1] = nxt_copy
                        idx += 1
                        continue
                merged.append(cur)
                idx += 1
            chunks = merged

        counters: dict[str, int] = {}
        for chunk in chunks:
            doc_id = chunk["document_id"]
            counters[doc_id] = counters.get(doc_id, 0) + 1
            chunk["chunk_index"] = counters[doc_id] - 1

        return chunks


    def chunk_jsonl(

        self,

        input_path: str | Path,

        output_path: str | Path,

    ) -> list[dict[str, Any]]:

        """Read records.jsonl and write chunks.jsonl."""

        input_path = Path(input_path)

        output_path = Path(output_path)



        records: list[dict[str, Any]] = []

        with input_path.open("r", encoding="utf-8") as handle:

            for line_number, line in enumerate(handle, start=1):

                if not line.strip():

                    continue

                try:

                    record = json.loads(line)

                except json.JSONDecodeError as exc:

                    raise ValueError(

                        f"Invalid JSON on line {line_number} of {input_path}"

                    ) from exc



                if not isinstance(record, dict):

                    raise ValueError(

                        f"Expected a JSON object on line {line_number}."

                    )

                records.append(record)



        chunks = self.chunk_records(records)



        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as handle:

            for chunk in chunks:

                handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")



        return chunks
