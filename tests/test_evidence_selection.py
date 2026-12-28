"""Regression tests for passage coverage and provenance."""
from src.retrieval.evidence_selection import question_facets, select_passages

def test_compound_question_keeps_results_and_methodology():
    facets = question_facets("What are the key findings and what technologies improve the model?")
    assert len(facets) == 2
    result = {"chunk_id": "r", "section_heading": "RESULT AND ANALYSIS",
              "text": "The experiment has no completed measurements."}
    method = {"chunk_id": "m", "section_heading": "METHODOLOGY",
              "text": "The system uses dense retrieval and BM25."}
    future = {"chunk_id": "f", "section_heading": "Future Scope",
              "text": "Evaluate additional technologies in future."}
    selected = select_passages(facets, [[future, method, result], [future, result, method]], 2)
    assert [c["chunk_id"] for c in selected] == ["r", "m"]

def test_passages_do_not_duplicate_same_chunk():
    a = {"chunk_id": "a", "upload_id": "doc", "text": "A method."}
    b = {"chunk_id": "b", "upload_id": "doc", "text": "Another method."}
    assert len(select_passages(["method", "method"], [[a, b], [a, b]], 3)) == 2

def test_excerpt_distinguishes_plans_from_results():
    from src.generation.answer_generator import _section_excerpts
    sources = [{"citation_id": 1, "section_heading": "RESULT AND ANALYSIS",
                "text": "The design has no completed measurements."},
               {"citation_id": 2, "section_heading": "METHODOLOGY",
                "text": "The proposed system uses embeddings and BM25."}]
    result = _section_excerpts("What are the findings and technologies?", sources, "test")
    assert result["answer_method"] == "source_excerpt"
    assert "no completed measurements" in result["answer"]
    assert [s["citation_id"] for s in result["sources"]] == [1, 2]

def test_overview_and_improvements_use_matching_sections():
    from src.generation.answer_generator import _section_excerpts
    sources = [
        {"citation_id": 1, "section_heading": "INTRODUCTION",
         "text": "Retrieval combines search and generation."},
        {"citation_id": 2, "section_heading": "ABSTRACT",
         "text": "This project focuses on preserving document structure."},
        {"citation_id": 3, "section_heading": "METHODOLOGY",
         "text": "The proposed system uses embeddings and BM25."},
    ]
    result = _section_excerpts("What does the paper describe and what enhancements overcome the problem?", sources, "test")
    assert "preserving document structure" in result["answer"]
    assert "embeddings and BM25" in result["answer"]
    assert [s["citation_id"] for s in result["sources"]] == [2, 3]

def test_existing_and_future_intents_are_distinct():
    from src.retrieval.evidence_selection import evidence_intent
    assert evidence_intent("what the existing model do") == "existing"
    assert evidence_intent("what technologies are used to solve the problem in existing one") == "existing"
    assert evidence_intent("technologies used to overcome the existing one") == "methods"
    assert evidence_intent("what they suggest for future enhancements") == "future"

def test_future_and_methods_excerpt_are_separate():
    from src.generation.answer_generator import _section_excerpts
    sources = [
        {"citation_id": 1, "section_heading": "METHODOLOGY",
         "text": "The proposed system uses dense embeddings and BM25."},
        {"citation_id": 2, "section_heading": "Future Scope",
         "text": "Evaluate additional embedding models and rerankers."},
    ]
    result = _section_excerpts("What technologies overcome the problem and what future enhancements are suggested?", sources, "test")
    assert "dense embeddings" in result["answer"]
    assert "additional embedding models" in result["answer"]
    assert [s["citation_id"] for s in result["sources"]] == [1, 2]

def test_compound_answer_must_cover_each_part():
    from unittest.mock import patch
    from src.generation.answer_generator import _verify_question_coverage
    with patch("src.generation.answer_generator._call_ollama", return_value="INCOMPLETE"):
        assert not _verify_question_coverage("Why does it fail and how is it improved?",
                                             "It is improved [1].", "test", "local")

def test_evaluation_plan_is_distinct_from_results():
    from src.retrieval.evidence_selection import evidence_intent
    assert evidence_intent("How will the proposed system be evaluated?") == "evaluation_plan"
    assert evidence_intent("What results were reported?") == "results"

def test_fallback_identifies_unanswered_parts():
    from src.generation.answer_generator import _section_excerpts
    result = _section_excerpts("What is the aim and what future work is suggested?", [
        {"citation_id": 1, "section_heading": "ABSTRACT",
         "text": "This project focuses on improving document retrieval."}
    ], "test")
    assert result["unanswered_parts"]
    assert "future work" in result["unanswered_parts"][0]


def test_dedicated_future_scope_beats_conclusion_and_future_scope():
    conclusion = {
        "chunk_id": "conc",
        "section_heading": "CONCLUSION AND FUTURE SCOPE",
        "text": "The proposed system integrates dynamic chunking and hybrid retrieval.",
    }
    future = {
        "chunk_id": "fut",
        "section_heading": "Future Scope",
        "text": "Evaluate additional rerankers and embedding models in future work.",
    }
    selected = select_passages(
        ["what future enhancements are suggested"],
        [[conclusion, future]],
        1,
    )
    assert [c["chunk_id"] for c in selected] == ["fut"]


def test_acknowledgments_excluded_and_pdf_overview_intents():
    from src.retrieval.evidence_selection import evidence_intent

    ack = {"chunk_id": "ack", "section_heading": "Acknowledgments", "text": "We thank everyone."}
    abstract = {"chunk_id": "abs", "section_heading": "Abstract", "text": "This paper describes RAG."}
    selected = select_passages(["what the paper describes"], [[ack, abstract]], 2)
    assert [c["chunk_id"] for c in selected] == ["abs"]
    assert evidence_intent("why this is needed") == "overview"
    assert evidence_intent("how they tackle the problems") == "methods"


def test_build_source_repairs_pdf_line_wrap_hyphen_only():
    from src.generation.answer_generator import _build_source

    source = _build_source({
        "file_name": "paper.pdf",
        "section_heading": "1\nIntroduction",
        "text": "Models combine non-parametric mem- ory and pre-trained knowl- edge.",
    }, 1)
    assert source["section_heading"] == "1 Introduction"
    assert "non-parametric memory" in source["text"]
    assert "pre-trained knowledge" in source["text"]


def test_results_heading_does_not_override_topic_match():
    from src.retrieval.evidence_selection import evidence_intent

    assert evidence_intent("What datasets are used to evaluate RAG?") == "datasets"
    assert evidence_intent("What datasets are used in this study?") == "datasets"
    strat = {"chunk_id": "strat", "section_heading": "3 Evaluation Strategies", "text": "Faithfulness metric."}
    wikieval = {"chunk_id": "wiki", "section_heading": "4 The WikiEval Dataset", "text": "We construct WikiEval dataset."}
    assert [c["chunk_id"] for c in select_passages(["What datasets are used in this study?"], [[strat, wikieval]], 1)] == ["wiki"]
    qa_chunk = {
        "chunk_id": "qa",
        "section_heading": "4.1 Open-domain Question Answering",
        "text": "On Natural Questions, RAG achieves strong exact match results.",
    }
    wrong_results = {
        "chunk_id": "wrong",
        "section_heading": "4.5 Additional Results",
        "text": "Jeopardy human evaluation on world leaders.",
    }
    selected = select_passages(
        ["What are the key findings or results on Natural Questions?"],
        [[qa_chunk, wrong_results]],
        1,
    )
    assert [c["chunk_id"] for c in selected] == ["qa"]


def test_comparison_balances_multiple_documents():
    doc_a1 = {"chunk_id": "a1", "upload_id": "doc_a", "text": "Dense retrieval with FAISS."}
    doc_a2 = {"chunk_id": "a2", "upload_id": "doc_a", "text": "BM25 lexical search."}
    doc_a3 = {"chunk_id": "a3", "upload_id": "doc_a", "text": "Dynamic chunking."}
    doc_b1 = {"chunk_id": "b1", "upload_id": "doc_b", "text": "DPR dense passage retriever."}
    selected = select_passages(
        ["Compare dense retrieval"],
        [[doc_a1, doc_a2, doc_a3, doc_b1]],
        4,
        balance_documents=True,
    )
    assert [c["upload_id"] for c in selected[:2]] == ["doc_a", "doc_b"]


def test_instruction_demonstration_appendix_is_excluded():
    demo = {
        "chunk_id": "demo",
        "section_heading": "D FULL LIST OF INSTRUCTIONS AND DEMONSTRATIONS FOR GPT-4",
        "text": "Identify the two types of computer memory. [ISREL=Relevant]",
    }
    method = {
        "chunk_id": "method",
        "section_heading": "3.1 PROBLEM FORMALIZATION AND OVERVIEW",
        "text": "SELF-RAG trains a language model to retrieve, generate, and critique.",
    }
    selected = select_passages(
        ["What technologies and methods are used in the proposed system?"],
        [[demo, method]],
        2,
    )
    assert [c["chunk_id"] for c in selected] == ["method"]


def test_coordinated_noun_phrases_are_not_split_into_fragments():
    q = "What technologies and methods are used in the proposed system?"
    assert question_facets(q) == [q.rstrip("?")]
    q2 = "What are the project objectives and future enhancements?"
    assert len(question_facets(q2)) == 2


def test_evaluation_strategies_preferred_for_methods_and_comparison_balances_per_doc_pools():
    from src.retrieval.evidence_selection import evidence_intent

    exp = {"chunk_id": "exp", "section_heading": "5 Experiments", "text": "Accuracy results."}
    strat = {"chunk_id": "strat", "section_heading": "3 Evaluation Strategies", "text": "Faithfulness and answer relevance."}
    selected = select_passages(
        ["What technologies and methods are used in the proposed system?"],
        [[exp, strat]],
        1,
    )
    assert [c["chunk_id"] for c in selected] == ["strat"]
    assert evidence_intent("what's difference between these selected projects") == "comparison"

    p1 = [{"chunk_id": "a1", "upload_id": "doc_a", "section_heading": "Abstract", "text": "Ragas evaluates RAG."}]
    p2 = [{"chunk_id": "b1", "upload_id": "doc_b", "section_heading": "Abstract", "text": "SELF-RAG uses reflection tokens."}]
    balanced = select_passages(["difference between these projects"], [p1, p2], 2, balance_documents=True)
    assert [c["upload_id"] for c in balanced] == ["doc_a", "doc_b"]


def test_related_work_is_penalized_for_methods_queries():
    related = {
        "chunk_id": "rw",
        "section_heading": "7 Related Work",
        "text": "Prior work explored dual-encoder frameworks and neural retrieval architectures.",
    }
    methods = {
        "chunk_id": "meth",
        "section_heading": "2 Methods",
        "text": "We explore RAG models using an input sequence to retrieve documents.",
    }
    selected = select_passages(
        ["methodology method model architecture framework"],
        [[related, methods]],
        1,
    )
    assert [c["chunk_id"] for c in selected] == ["meth"]

    results = {
        "chunk_id": "res",
        "section_heading": "6.2 Results",
        "text": "The joint training model improves Natural Questions accuracy.",
    }
    overview = {
        "chunk_id": "ov",
        "section_heading": "3.1 Overview",
        "text": "The dual-encoder model encodes questions and passages into dense vectors.",
    }
    selected_methods = select_passages(
        ["methodology method model architecture framework"],
        [[results, overview]],
        1,
    )
    assert [c["chunk_id"] for c in selected_methods] == ["ov"]


def test_is_document_level_query_distinguishes_files_from_concepts():
    from src.retrieval.evidence_selection import is_document_level_query

    assert is_document_level_query("Compare the methodologies of all uploaded research papers.") is True
    assert is_document_level_query("what's difference between these selected projects") is True
    assert is_document_level_query("Give the aims of the all projects") is True
    assert is_document_level_query("compare both documents") is True
    assert is_document_level_query("What is the difference between dense retrieval, BM25 and hybrid retrieval?") is False
    assert is_document_level_query("Compare RAG-Sequence and RAG-Token") is False
    assert is_document_level_query("Compare the methodologies used in the research papers.") is True
    assert is_document_level_query("Which techniques are common across multiple papers?") is True
    assert is_document_level_query("How do the research findings differ between the papers?") is True
    assert is_document_level_query("Identify the similarities and differences between the proposed architectures.") is True
    assert is_document_level_query("Which paper provides the strongest evidence for improving retrieval performance?") is True
    assert is_document_level_query("Which research paper proposes a more effective approach, and what evidence supports the comparison?") is True
    assert is_document_level_query("Compare research paper5.pdf and research paper6.pdf") is True


def test_18_question_intents_and_facets():
    from src.retrieval.evidence_selection import evidence_intent

    assert evidence_intent("What are the major contributions of this research?") == "overview"
    assert evidence_intent("What common problems are addressed across the uploaded papers?") == "existing"
    assert evidence_intent("Identify research gaps that appear across the uploaded papers.") == "existing"
    assert evidence_intent("Which paper provides the strongest evidence for improving retrieval performance?") == "comparison"
    assert evidence_intent("How do the research findings differ between the papers?") == "comparison"
    q12 = "Which research paper proposes a more effective approach, and what evidence supports the comparison?"
    assert len(question_facets(q12)) == 1


def test_concept_comparison_prefers_matching_terms_over_abstract_heading():
    intro = {
        "chunk_id": "intro",
        "section_heading": "INTRODUCTION",
        "text": "RAG combines information retrieval with language model generation.",
    }
    methodology = {
        "chunk_id": "meth",
        "section_heading": "METHODOLOGY",
        "text": "Dense retrieval uses embeddings while BM25 provides lexical retrieval in hybrid retrieval.",
    }
    selected = select_passages(
        ["What is the difference between dense retrieval, BM25 and hybrid retrieval?"],
        [[intro, methodology]],
        1,
    )
    assert [c["chunk_id"] for c in selected] == ["meth"]
