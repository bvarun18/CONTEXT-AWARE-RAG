from src.chunking.dynamic_chunker import ChunkingConfig, DynamicChunker


def make_record(
    text,
    document_id="doc1",
    heading=None,
    is_heading=False,
    file_type="docx",
):
    return {
        "document_id": document_id,
        "file_name": f"{document_id}.{file_type}",
        "file_type": file_type,
        "source_path": f"data/raw/{document_id}.{file_type}",
        "page_number": 1,
        "section_heading": heading,
        "text": text,
        "is_heading": is_heading,
        "metadata": {},
    }


def test_empty_input_returns_no_chunks():
    assert DynamicChunker().chunk_records([]) == []


def test_short_document_preserves_text():
    text = "Retrieval uses document evidence to answer a question."
    chunks = DynamicChunker().chunk_records([
        make_record(text, heading="Introduction")
    ])

    assert len(chunks) == 1
    assert text in chunks[0]["text"]
    assert chunks[0]["document_id"] == "doc1"
    assert chunks[0]["section_heading"] == "Introduction"


def test_heading_is_attached_as_chunk_context():
    records = [
        make_record(
            "Retrieval Methods",
            heading="Retrieval Methods",
            is_heading=True,
        ),
        make_record(
            "Dense retrieval searches embeddings for semantically related text.",
            heading="Retrieval Methods",
        ),
    ]

    chunks = DynamicChunker().chunk_records(records)

    assert len(chunks) == 1
    assert "Dense retrieval searches embeddings" in chunks[0]["text"]
    assert chunks[0]["section_heading"] == "Retrieval Methods"


def test_chunks_do_not_mix_documents():
    records = [
        make_record("First document content.", document_id="doc1"),
        make_record("Second document content.", document_id="doc2"),
    ]

    chunks = DynamicChunker().chunk_records(records)

    assert {chunk["document_id"] for chunk in chunks} == {"doc1", "doc2"}

    for chunk in chunks:
        if chunk["document_id"] == "doc1":
            assert "Second document content" not in chunk["text"]
        else:
            assert "First document content" not in chunk["text"]


def test_section_change_starts_new_chunk():
    records = [
        make_record("Content about retrieval.", heading="Retrieval"),
        make_record("Content about generation.", heading="Generation"),
    ]

    chunks = DynamicChunker().chunk_records(records)

    assert len(chunks) == 2
    assert chunks[0]["section_heading"] == "Retrieval"
    assert chunks[1]["section_heading"] == "Generation"


def test_long_text_is_split_to_respect_maximum():
    text = " ".join(f"word{i}" for i in range(700))

    config = ChunkingConfig(
        target_words=100,
        min_words=20,
        max_words=120,
        overlap_words=10,
    )

    chunks = DynamicChunker(config).chunk_records([
        make_record(text, file_type="txt")
    ])

    assert len(chunks) > 1
    assert all(chunk["word_count"] <= 120 for chunk in chunks)


def test_chunk_ids_are_unique():
    records = [
        make_record("First paragraph.", heading="Section A"),
        make_record("Second paragraph.", heading="Section B"),
    ]

    chunks = DynamicChunker().chunk_records(records)
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_source_metadata_is_preserved():
    record = make_record("Useful source content.", heading="Source Section")
    record["metadata"] = {"paragraph_index": 7}

    chunks = DynamicChunker().chunk_records([record])

    assert chunks[0]["file_name"] == record["file_name"]
    assert chunks[0]["source_path"] == record["source_path"]
    assert chunks[0]["page_numbers"] == [1]
    assert (
        chunks[0]["metadata"]["source_metadata"]["paragraph_index"] == 7
    )

def test_long_section_applies_overlap_between_adjacent_chunks():
    from src.chunking.dynamic_chunker import ChunkingConfig, DynamicChunker

    text = " ".join(
        f"Sentence number {i} explains retrieval and document context."
        for i in range(1, 61)
    )

    record = {
        "document_id": "overlap_test",
        "file_name": "overlap_test.txt",
        "file_type": "txt",
        "source_path": "overlap_test.txt",
        "page_number": 1,
        "section_heading": "Retrieval",
        "is_heading": False,
        "text": text,
        "metadata": {},
    }

    config = ChunkingConfig(
        target_words=100,
        min_words=40,
        max_words=140,
        overlap_words=20,
    )

    chunks = DynamicChunker(config).chunk_records([record])

    assert len(chunks) > 1

    for previous, current in zip(chunks, chunks[1:]):
        previous_words = previous["text"].split()
        current_words = current["text"].split()

        overlap = 0
        for size in range(min(len(previous_words), len(current_words)), 0, -1):
            if previous_words[-size:] == current_words[:size]:
                overlap = size
                break

        assert overlap == config.overlap_words, (
            f"Expected {config.overlap_words} overlapping words between "
            f"chunks {previous['chunk_index']} and {current['chunk_index']}, "
            f"but found {overlap}."
        )

def test_explicit_chunk_boundary_prevents_record_merging():
    records = [
        make_record(
            "This paragraph explains the introduction.",
            heading="Demonstrations",
        ),
        make_record(
            "Instruction What is the capital of France? "
            "Need retrieval? Yes. This is only a demonstration.",
            heading="Demonstrations",
        ),
        make_record(
            "Instruction Explain cellular respiration. "
            "Need retrieval? Yes. This is another demonstration.",
            heading="Demonstrations",
        ),
    ]

    records[1]["metadata"] = {
        "chunk_boundary_before": True
    }
    records[2]["metadata"] = {
        "chunk_boundary_before": True
    }

    chunks = DynamicChunker().chunk_records(records)

    assert len(chunks) == 3

    assert "introduction" in chunks[0]["text"].lower()
    assert "capital of france" in chunks[1]["text"].lower()
    assert "cellular respiration" in chunks[2]["text"].lower()


def test_clean_heading_collapses_newlines_and_whitespace():
    assert DynamicChunker._clean_heading("3.1\n  Self-RAG\t  Training  ") == "3.1 Self-RAG Training"
    assert DynamicChunker._clean_heading("   \n  ") is None
    assert DynamicChunker._clean_heading(None) is None


def test_noise_artifacts_are_filtered_for_pdf_only():
    records = [
        make_record("1", file_type="pdf", heading="Intro"),
        make_record("Preprint.", file_type="pdf", heading="Intro"),
        make_record("16", file_type="pdf", heading="Appendix"),
        make_record("Published as a conference paper at ICLR 2024", file_type="pdf", heading="Intro"),
        make_record("Actual body paragraph about retrieval.", file_type="pdf", heading="Intro"),
        make_record("42", file_type="txt", heading="Numbers"),
    ]
    chunks = DynamicChunker().chunk_records(records)
    texts = [c["text"] for c in chunks]
    assert any("Actual body paragraph" in t for t in texts)
    assert any(t.strip() == "42" for t in texts)
    assert not any(t.strip() in {"1", "16", "Preprint."} for t in texts)


def test_large_pdf_table_is_split_repeating_header():
    header = "Table 2: Model | Dataset | Accuracy | F1"
    rows = [f"Model{i} | Benchmark{i % 5} | {70 + (i % 25)}.{i % 9}% | 0.{60 + (i % 30)}" for i in range(60)]
    table_text = "\n".join([header] + rows)
    rec = make_record(table_text, file_type="pdf", heading="Results")
    rec["metadata"] = {"source": "pdf_table"}

    config = ChunkingConfig(target_words=100, min_words=20, max_words=120, overlap_words=10)
    chunks = DynamicChunker(config).chunk_records([rec])

    assert len(chunks) > 1
    assert all(c["word_count"] <= 120 for c in chunks)
    assert all(c["text"].startswith(header) for c in chunks)


def test_short_parent_section_intro_merges_into_subsection():
    records = [
        make_record("In this section we describe our experimental setup.", file_type="pdf", heading="4 Experimental Setup"),
        make_record(
            "We evaluate our retrieval model on Natural Questions, TriviaQA, and HotpotQA using exact match and recall metrics.",
            file_type="pdf",
            heading="4.1 Datasets",
        ),
    ]
    chunks = DynamicChunker().chunk_records(records)
    assert len(chunks) == 1
    assert "experimental setup" in chunks[0]["text"].lower()
    assert "Natural Questions" in chunks[0]["text"]
    assert "4 Experimental Setup" in chunks[0]["section_headings"]
    assert "4.1 Datasets" in chunks[0]["section_headings"]


def test_low_coherence_triggers_split_past_75_percent_target():
    topic_a = " ".join(["neural", "retrieval", "embedding", "vector", "dense", "faiss", "query", "ranking"] * 10)
    topic_b = " ".join(["compiler", "register", "allocation", "bytecode", "assembly", "kernel", "cache", "mutex"] * 6)
    records = [
        make_record(topic_a, file_type="pdf", heading="Overview"),
        make_record(topic_b, file_type="pdf", heading="Overview"),
    ]
    config = ChunkingConfig(
        target_words=100,
        min_words=20,
        max_words=180,
        overlap_words=0,
        coherence_threshold=0.08,
    )
    chunks = DynamicChunker(config).chunk_records(records)
    assert len(chunks) == 2
    assert "faiss" in chunks[0]["text"] and "bytecode" not in chunks[0]["text"]
    assert "bytecode" in chunks[1]["text"]


def test_context_prefix_can_be_disabled():
    records = [
        make_record("My Research Paper", heading="My Research Paper", is_heading=True),
        make_record("Dense retrieval uses neural encoders.", heading="Methods"),
    ]
    chunks_on = DynamicChunker(ChunkingConfig(include_context_prefix=True)).chunk_records(records)
    chunks_off = DynamicChunker(ChunkingConfig(include_context_prefix=False)).chunk_records(records)

    assert "Document:" in chunks_on[0]["context_text"]
    assert "Document:" not in chunks_off[0]["context_text"]
    assert "Section:" not in chunks_off[0]["context_text"]
    assert chunks_off[0]["context_text"] == chunks_off[0]["text"]
