"""Semantic and structure-aware baseline chunking.

This strategy respects document and section boundaries, then uses sentence
embedding similarity to find topic shifts within each section. It is intended
as a comparison baseline, separate from the context-aware DynamicChunker.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class Encoder(Protocol):
    def encode(self, sentences: list[str], **kwargs: Any) -> Any: ...


@dataclass
class SemanticStructureConfig:
    target_words: int = 180
    min_words: int = 60
    max_words: int = 260
    similarity_threshold: float = 0.55
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    def __post_init__(self) -> None:
        if self.min_words < 1:
            raise ValueError("min_words must be at least 1.")
        if self.target_words < self.min_words:
            raise ValueError("target_words must be >= min_words.")
        if self.max_words < self.target_words:
            raise ValueError("max_words must be >= target_words.")
        if not -1.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between -1 and 1.")


class SemanticStructureChunker:
    """Create chunks using structural boundaries and semantic topic shifts.

    Headings and document changes always form boundaries. PDF table records
    remain separate. Within a section, adjacent sentences are grouped until
    the target size is reached or semantic similarity indicates a topic shift.
    """

    def __init__(
        self,
        config: SemanticStructureConfig | None = None,
        encoder: Encoder | None = None,
    ) -> None:
        self.config = config or SemanticStructureConfig()
        self._encoder = encoder

    def _get_encoder(self) -> Encoder:
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(
                self.config.embedding_model,
                device="cpu",
            )
        return self._encoder

    @staticmethod
    def _word_count(text: str) -> int:
        return len(re.findall(r"\b[\w'-]+\b", text, flags=re.UNICODE))

    @staticmethod
    def _stable_id(material: str) -> str:
        digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]
        return f"semantic_{digest}"

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        text = text.strip()
        if not text:
            return []
        # Keep punctuation with its sentence. Newlines also provide useful
        # boundaries for extracted academic paragraphs and list-like text.
        parts = re.split(r"(?<=[.!?])\s+|\n+", text)
        return [part.strip() for part in parts if part.strip()]

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._get_encoder().encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("Embedding model returned an unexpected shape.")
        if not np.isfinite(vectors).all():
            raise ValueError("Embedding model returned invalid values.")
        return vectors

    def _split_oversized_sentence(self, sentence: str) -> list[str]:
        words = sentence.split()
        if len(words) <= self.config.max_words:
            return [sentence]
        return [
            " ".join(words[start:start + self.config.max_words])
            for start in range(0, len(words), self.config.max_words)
        ]

    def _make_chunk(
        self,
        units: list[tuple[str, dict[str, Any]]],
        chunk_index: int,
        method: str,
    ) -> dict[str, Any]:
        text = "\n\n".join(unit_text for unit_text, _ in units).strip()
        source_records = [record for _, record in units]
        first = source_records[0]
        pages = list(dict.fromkeys(
            record.get("page_number")
            for record in source_records
            if record.get("page_number") is not None
        ))
        headings = list(dict.fromkeys(
            record.get("section_heading")
            for record in source_records
            if record.get("section_heading")
        ))
        parent_ids = []
        for record in source_records:
            record_id = record.get("record_id")
            if not record_id:
                identity = {
                    "document_id": record.get("document_id"),
                    "file_name": record.get("file_name"),
                    "source_path": record.get("source_path"),
                    "page_number": record.get("page_number"),
                    "section_heading": record.get("section_heading"),
                    "text": str(record.get("text") or "").strip(),
                }
                canonical = json.dumps(
                    identity, ensure_ascii=False, sort_keys=True
                )
                record_id = "rec_" + hashlib.sha256(
                    canonical.encode("utf-8")
                ).hexdigest()[:16]
            if record_id not in parent_ids:
                parent_ids.append(record_id)
        identity = {
            "document_id": first.get("document_id"),
            "chunk_index": chunk_index,
            "text": text,
            "parent_record_ids": parent_ids,
        }
        material = json.dumps(identity, ensure_ascii=False, sort_keys=True)
        return {
            "chunk_id": self._stable_id(material),
            "document_id": first.get("document_id"),
            "file_name": first.get("file_name"),
            "file_type": first.get("file_type"),
            "source_path": first.get("source_path"),
            "page_number": pages[0] if len(pages) == 1 else None,
            "page_numbers": pages,
            "section_heading": headings[-1] if headings else None,
            "section_headings": headings,
            "text": text,
            # Keep the baseline free of the dynamic chunker's added document
            # and section context so the experiment isolates chunk boundaries.
            "context_text": text,
            "word_count": self._word_count(text),
            "chunk_index": chunk_index,
            "parent_record_ids": parent_ids,
            "metadata": {
                "chunking_method": method,
                "chunking_config": asdict(self.config),
                "source_metadata": [
                    record.get("metadata", {}) for record in source_records
                ],
                "semantic_similarity_used": method == "semantic_structure",
            },
        }

    def chunk_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not records:
            return []

        chunks: list[dict[str, Any]] = []
        active_document: str | None = None
        active_heading: str | None = None
        pending: list[tuple[str, dict[str, Any], np.ndarray]] = []

        def pending_text() -> str:
            return "\n\n".join(text for text, _, _ in pending).strip()

        def flush() -> None:
            nonlocal pending
            if pending:
                plain_units = [(text, record) for text, record, _ in pending]
                chunks.append(self._make_chunk(
                    plain_units, len(chunks), "semantic_structure"
                ))
                pending = []

        def add_section_units(section_records: list[dict[str, Any]]) -> None:
            nonlocal pending
            sentences: list[tuple[str, dict[str, Any]]] = []
            for record in section_records:
                text = str(record.get("text") or "").strip()
                if not text:
                    continue
                metadata = record.get("metadata") or {}
                if metadata.get("source") == "pdf_table":
                    flush()
                    # Table content is retained as one indivisible unit.
                    chunks.append(self._make_chunk(
                        [(text, record)], len(chunks), "semantic_structure_table"
                    ))
                    continue
                for sentence in self._split_sentences(text):
                    for piece in self._split_oversized_sentence(sentence):
                        sentences.append((piece, record))

            if not sentences:
                return

            vectors = self._embed([sentence for sentence, _ in sentences])
            for (sentence, record), vector in zip(sentences, vectors):
                if pending:
                    current_words = self._word_count(pending_text())
                    centroid = np.mean(
                        np.stack([item[2] for item in pending]), axis=0
                    )
                    norm = float(np.linalg.norm(centroid))
                    if norm:
                        centroid = centroid / norm
                    similarity = float(np.dot(centroid, vector))
                    topic_shift = (
                        current_words >= self.config.min_words
                        and similarity < self.config.similarity_threshold
                    )
                    target_reached = current_words >= self.config.target_words
                    size_exceeded = (
                        current_words + self._word_count(sentence)
                        > self.config.max_words
                    )
                    if topic_shift or target_reached or size_exceeded:
                        flush()

                pending.append((sentence, record, vector))

                if self._word_count(pending_text()) >= self.config.max_words:
                    flush()

        section_records: list[dict[str, Any]] = []

        for record in records:
            document_id = str(
                record.get("document_id")
                or record.get("file_name")
                or "unknown"
            )
            if active_document is not None and document_id != active_document:
                if section_records:
                    add_section_units(section_records)
                    flush()
                    section_records = []
                else:
                    flush()
                active_heading = None
            active_document = document_id

            text = str(record.get("text") or "").strip()
            if not text:
                continue

            if record.get("is_heading"):
                flush()
                if section_records:
                    add_section_units(section_records)
                    flush()
                    section_records = []
                active_heading = text
                continue

            heading = record.get("section_heading")
            if heading and active_heading and str(heading) != active_heading:
                flush()
                if section_records:
                    add_section_units(section_records)
                    flush()
                    section_records = []
            if heading:
                active_heading = str(heading)

            section_records.append(record)

        if section_records:
            add_section_units(section_records)
        flush()

        # Chunk indexes are local to each document, as in the other chunkers.
        counters: dict[str, int] = {}
        for chunk in chunks:
            doc_id = str(chunk.get("document_id") or "unknown")
            counters[doc_id] = counters.get(doc_id, 0) + 1
            chunk["chunk_index"] = counters[doc_id] - 1
        return chunks
