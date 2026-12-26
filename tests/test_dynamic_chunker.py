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
