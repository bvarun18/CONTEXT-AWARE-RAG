
def test_workspace_selection_is_respected(monkeypatch):
    import src.api as api

    docs = [{"upload_id": "a" * 32}, {"upload_id": "b" * 32}]
    monkeypatch.setattr(api, "list_documents", lambda: docs)
    captured = {}
    def retrieve(**kwargs):
        captured["documents"] = kwargs["documents"]
        return []
    monkeypatch.setattr(api, "retrieve_from_collection", retrieve)
    monkeypatch.setattr(api, "generate_answer", lambda question, **kwargs: {"answer": "test"})
    api.ask(api.AskRequest(question="What is the aim?", selected_upload_ids=["a" * 32]))
    assert captured["documents"] == docs[:1]


def test_unknown_workspace_selection_is_rejected(monkeypatch):
    import src.api as api
    from fastapi import HTTPException
    import pytest

    monkeypatch.setattr(api, "list_documents", lambda: [])
    with pytest.raises(HTTPException) as exc:
        api.ask(api.AskRequest(question="What is the aim?", selected_upload_ids=["a" * 32]))
    assert exc.value.status_code == 404


def test_ask_returns_retrieval_trace(monkeypatch):
    import src.api as api

    docs = [{"upload_id": "a" * 32}]
    monkeypatch.setattr(api, "list_documents", lambda: docs)
    monkeypatch.setattr(
        api,
        "retrieve_from_collection",
        lambda **kwargs: [
            {
                "chunk_id": "c1",
                "file_name": "paper.pdf",
                "section_heading": "ABSTRACT",
                "page_numbers": [1],
                "retrieval_methods": ["dense", "bm25"],
                "cross_encoder_score": 3.5,
                "text": "This paper improves retrieval quality.",
            }
        ],
    )
    monkeypatch.setattr(
        api,
        "generate_answer",
        lambda question, **kwargs: {
            "answer": "It improves retrieval quality [1].",
            "sources": [{"citation_id": 1, "chunk_id": "c1"}],
            "grounded": True,
            "answer_verified": True,
            "verification_status": "verified",
        },
    )
    response = api.ask(api.AskRequest(question="What is the aim of the paper?"))
    trace = response["retrieval_trace"]
    assert trace["intent"] == "summary"
    assert trace["documents_searched"] == 1
    assert trace["selected_count"] == 1
    assert trace["verification_status"] == "verified"
    assert trace["passages"][0]["used_in_answer"] is True
    assert trace["passages"][0]["methods"] == ["dense", "bm25"]
    assert trace["timings"]["total_ms"] >= 0


def test_followup_question_uses_conversation_history(monkeypatch):
    import src.api as api

    docs = [{"upload_id": "a" * 32}]
    monkeypatch.setattr(api, "list_documents", lambda: docs)
    captured = {}

    def fake_retrieve(**kwargs):
        captured["query"] = kwargs["query"]
        return []

    monkeypatch.setattr(api, "retrieve_from_collection", fake_retrieve)
    monkeypatch.setattr(api, "generate_answer", lambda question, **kwargs: {"answer": "ok"})
    api.ask(api.AskRequest(
        question="I need clear explanation for above question'",
        conversation_history=[
            {"role": "user", "content": "What technologies and methods are used in the proposed system?"},
            {"role": "assistant", "content": "Some answer"},
        ],
    ))
    assert captured["query"] == "What technologies and methods are used in the proposed system"


def test_generic_comparison_retrieves_per_document(monkeypatch):
    import src.api as api

    docs = [{"upload_id": "a" * 32}, {"upload_id": "b" * 32}]
    monkeypatch.setattr(api, "list_documents", lambda: docs)
    calls = []
    captured_gen = {}

    def fake_retrieve(**kwargs):
        doc_id = kwargs["documents"][0]["upload_id"]
        query = kwargs["query"]
        calls.append((doc_id, query))
        tag = "method" if "methodology" in query else "abstract"
        return [{
            "chunk_id": f"{doc_id}-{tag}",
            "upload_id": doc_id,
            "section_heading": "Methodology" if tag == "method" else "Abstract",
            "text": f"Summary {doc_id} {tag}",
        }]

    monkeypatch.setattr(api, "retrieve_from_collection", fake_retrieve)
    monkeypatch.setattr(
        api,
        "generate_answer",
        lambda question, **kwargs: (captured_gen.update(kwargs) or {"answer": "ok"}),
    )
    api.ask(api.AskRequest(
        question="what's difference between these selected projects",
        selected_upload_ids=["a" * 32, "b" * 32],
        top_k=3,
    ))
    doc_ids = [c[0] for c in calls]
    assert doc_ids.count("a" * 32) == 2
    assert doc_ids.count("b" * 32) == 2
    assert any("abstract" in c[1].lower() for c in calls)
    assert any("methodology" in c[1].lower() and "tools" in c[1].lower() for c in calls)
    # 2 documents get 4 chunks total (2 per doc: overview + methodology/model/tools).
    assert captured_gen["top_k"] == 4
    assert len(captured_gen["retrieved_chunks"]) == 4
    sections = [c["section_heading"] for c in captured_gen["retrieved_chunks"]]
    assert sections.count("Abstract") == 2
    assert sections.count("Methodology") == 2
    assert [c["upload_id"] for c in captured_gen["retrieved_chunks"]] == [
        "a" * 32, "a" * 32, "b" * 32, "b" * 32,
    ]


def test_typo_queries_detect_methodology_intent():
    from src.retrieval.query_analyzer import analyze_query

    q1 = analyze_query("i need clear explanation about the methodolgies used in this model")
    q2 = analyze_query("how hybrid retrival helps to overcome the existing problem in traditional model")
    assert q1["intent"] == "methodology"
    assert q2["intent"] == "methodology"
    assert "methodologies" in q1["key_concepts"]
    assert "retrieval" in q2["key_concepts"]


def test_all_docs_methodology_comparison_retrieves_one_focused_chunk_per_doc(monkeypatch):
    import src.api as api

    docs = [{"upload_id": ch * 32} for ch in "abcdefg"]
    monkeypatch.setattr(api, "list_documents", lambda: docs)
    calls = []
    captured_gen = {}

    def fake_retrieve(**kwargs):
        doc_id = kwargs["documents"][0]["upload_id"]
        calls.append((doc_id, kwargs["query"]))
        return [
            {
                "chunk_id": f"{doc_id}-rw",
                "upload_id": doc_id,
                "section_heading": "7 Related Work",
                "text": "Prior work architecture methodology.",
            },
            {
                "chunk_id": f"{doc_id}-meth",
                "upload_id": doc_id,
                "section_heading": "2 Methods",
                "text": f"Proposed methodology for {doc_id}.",
            },
        ]

    monkeypatch.setattr(api, "retrieve_from_collection", fake_retrieve)
    monkeypatch.setattr(
        api,
        "generate_answer",
        lambda question, **kwargs: (captured_gen.update(kwargs) or {"answer": "ok"}),
    )
    api.ask(api.AskRequest(
        question="Compare the methodologies of all uploaded research papers.",
        top_k=5,
    ))

    # 1 focused query per document (7 total), NOT 14 calls, and 1 chunk per document.
    assert len(calls) == 7
    assert all("methodology" in q.lower() and "compare" not in q.lower() for _, q in calls)
    assert captured_gen["top_k"] == 7
    chunks = captured_gen["retrieved_chunks"]
    assert len(chunks) == 7
    assert [c["section_heading"] for c in chunks] == ["2 Methods"] * 7
    assert [c["upload_id"] for c in chunks] == [d["upload_id"] for d in docs]


def test_all_projects_aims_query_retrieves_one_overview_chunk_per_doc(monkeypatch):
    import src.api as api
    from src.retrieval.query_analyzer import analyze_query

    assert analyze_query("Give the aims of the all projects")["intent"] == "summary"

    docs = [{"upload_id": ch * 32} for ch in "abcdefg"]
    monkeypatch.setattr(api, "list_documents", lambda: docs)
    calls = []
    captured_gen = {}

    def fake_retrieve(**kwargs):
        doc_id = kwargs["documents"][0]["upload_id"]
        calls.append((doc_id, kwargs["query"]))
        return [{
            "chunk_id": f"{doc_id}-abs",
            "upload_id": doc_id,
            "section_heading": "Abstract",
            "text": f"Aim of project {doc_id}.",
        }]

    monkeypatch.setattr(api, "retrieve_from_collection", fake_retrieve)
    monkeypatch.setattr(
        api,
        "generate_answer",
        lambda question, **kwargs: (captured_gen.update(kwargs) or {"answer": "ok"}),
    )
    api.ask(api.AskRequest(
        question="Give the aims of the all projects",
        top_k=5,
    ))

    assert len(calls) == 7
    assert all("abstract" in q.lower() and "aim" not in q.lower() or "purpose" in q.lower() for _, q in calls)
    assert captured_gen["top_k"] == 7
    assert len(captured_gen["retrieved_chunks"]) == 7


def test_concept_comparison_uses_cross_collection_retrieval_not_per_doc(monkeypatch):
    import src.api as api
    from src.retrieval.query_analyzer import analyze_query

    analysis = analyze_query("What is the difference between dense retrieval, BM25 and hybrid retrieval?")
    assert analysis["intent"] == "comparison"
    assert all("limitation" not in req.lower() for req in analysis["information_requirements"])

    docs = [{"upload_id": ch * 32} for ch in "abcdefg"]
    monkeypatch.setattr(api, "list_documents", lambda: docs)
    calls = []
    captured_gen = {}

    def fake_retrieve(**kwargs):
        calls.append(kwargs["documents"])
        return [{
            "chunk_id": "best-1",
            "upload_id": "a" * 32,
            "file_name": "paper3.pdf",
            "section_heading": "D. Embedding",
            "text": "Dense retrieval uses embeddings while BM25 uses sparse lexical matching.",
        }]

    monkeypatch.setattr(api, "retrieve_from_collection", fake_retrieve)
    monkeypatch.setattr(
        api,
        "generate_answer",
        lambda question, **kwargs: (captured_gen.update(kwargs) or {"answer": "ok"}),
    )
    api.ask(api.AskRequest(
        question="What is the difference between dense retrieval, BM25 and hybrid retrieval?",
        top_k=5,
    ))

    # Concept comparison searches the full collection ONCE (not 7 isolated per-doc calls).
    assert len(calls) == 1
    assert len(calls[0]) == 7
    assert captured_gen["top_k"] == 5


def test_delete_single_document_keeps_other_uploads(monkeypatch, tmp_path):
    import json
    import src.api as api

    uploads = tmp_path / "uploads"
    id_a = "a" * 32
    id_b = "b" * 32
    (uploads / id_a).mkdir(parents=True)
    (uploads / id_b).mkdir(parents=True)
    registry = uploads / "registry.json"
    registry.write_text(
        json.dumps([
            {"upload_id": id_a, "file_name": "paper_a.pdf"},
            {"upload_id": id_b, "file_name": "paper_b.pdf"},
        ]),
        encoding="utf-8",
    )

    monkeypatch.setattr(api, "UPLOAD_ROOT", uploads)
    monkeypatch.setattr(api.document_registry, "REGISTRY_PATH", registry)
    monkeypatch.setattr(api, "list_documents", lambda: json.loads(registry.read_text(encoding="utf-8")))

    res = api.delete_document(id_a)
    assert res == {"deleted": True, "upload_id": id_a, "file_name": "paper_a.pdf"}
    assert not (uploads / id_a).exists()
    assert (uploads / id_b).exists()
    remaining = json.loads(registry.read_text(encoding="utf-8"))
    assert [doc["upload_id"] for doc in remaining] == [id_b]


def test_compound_query_carries_subject_into_pronoun_facet(monkeypatch):
    import src.api as api

    docs = [{"upload_id": "a" * 32}, {"upload_id": "b" * 32}]
    monkeypatch.setattr(api, "list_documents", lambda: docs)
    seen_queries = []

    def fake_retrieve(**kwargs):
        seen_queries.append(kwargs["query"])
        return [{
            "chunk_id": f"c-{len(seen_queries)}",
            "upload_id": "a" * 32,
            "file_name": "research paper5.pdf",
            "section_heading": "4 The WikiEval Dataset",
            "text": "Ragas uses WikiEval dataset.",
        }]

    monkeypatch.setattr(api, "retrieve_from_collection", fake_retrieve)
    monkeypatch.setattr(api, "generate_answer", lambda question, **kwargs: {"answer": "ok"})
    api.ask(api.AskRequest(
        question="What is Ragas and what dataset does it use?",
        selected_upload_ids=["a" * 32, "b" * 32],
        top_k=4,
    ))
    assert len(seen_queries) == 2
    assert "ragas" in seen_queries[1].casefold()


def test_ambiguous_questions_request_clarification_without_retrieval(monkeypatch):
    import src.api as api
    from src.retrieval.query_analyzer import detect_ambiguity

    for q in (
        "explain this",
        "tell me the main thing",
        "what is good in this",
        "is it actually working",
        "is this same as other ai",
    ):
        assert detect_ambiguity(q), f"Expected ambiguity for: {q}"

    monkeypatch.setattr(
        api,
        "retrieve_from_collection",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("Should not retrieve for ambiguous query")),
    )
    res = api.ask(api.AskRequest(question="explain this", top_k=3))
    assert res["verification_status"] == "clarification_needed"
    assert res["answer_verified"] is False
    assert res["grounded"] is False
    assert res["sources"] == []
    assert "clarify" in res["answer"].casefold() or "which part" in res["answer"].casefold()


def test_ordinal_document_selector_targets_requested_document():
    import src.api as api

    docs = [
        {"upload_id": "a" * 32, "file_name": "first.pdf"},
        {"upload_id": "b" * 32, "file_name": "second.pdf"},
    ]
    assert [d["file_name"] for d in api._select_ordinal_document("Answer using only the second document.", docs)] == ["second.pdf"]
    assert [d["file_name"] for d in api._select_ordinal_document("Summarize from the first paper.", docs)] == ["first.pdf"]
    assert len(api._select_ordinal_document("Compare both documents.", docs)) == 2


def test_multi_facet_compound_split_for_system_self_rag_ragas():
    from src.retrieval.evidence_selection import question_facets

    facets = question_facets(
        "Compare our proposed system with Self-RAG and explain how Ragas could evaluate our system."
    )
    assert len(facets) == 2
    assert "Self-RAG" in facets[0]
    assert "Ragas" in facets[1]
