"""FastAPI interface for the Context-Aware RAG system."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
from src.generation import generate_answer
from src.retrieval import retrieve_from_collection
from src.retrieval.query_analyzer import (
    analyze_query,
    detect_ambiguity,
    normalize_query_text,
)
from src.retrieval.evidence_selection import (
    is_document_level_query,
    question_facets,
    select_passages,
)
from src.ingestion.document_registry import (
    list_documents,
    register_document,
)

import re
import uuid
from pathlib import Path

from fastapi import UploadFile, File
from src.ingestion.process_upload import (
    process_uploaded_document,
)
app = FastAPI(
    title="Context-Aware RAG API",
    description="Ask questions against the indexed document collection.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type"],
)

UPLOAD_ROOT = Path("data/uploads").resolve()
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".html", ".htm", ".txt"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Question to answer using the indexed documents.",
    )
    top_k: int = Field(default=3, ge=1, le=10)
    selected_upload_ids: list[str] | None = None
    conversation_history: list[dict[str, str]] = Field(default_factory=list)
    detailed_sources: bool = False


@app.get("/health")
def health():
    return {"status": "ok", "service": "context-aware-rag", "pipeline_version": "evidence-v5"}


def _build_retrieval_trace(
    query_analysis: dict,
    facets: list[str],
    documents_searched: int,
    candidate_k: int,
    total_candidates: int,
    selected_chunks: list[dict],
    response: dict,
    retrieval_ms: float,
    total_ms: float,
) -> dict:
    """Summarize each stage of retrieval, ranking, generation, and verification."""
    cited_ids = {
        source.get("chunk_id")
        for source in (response.get("sources") or [])
        if source.get("chunk_id")
    }
    cited_indices = {
        source.get("citation_id")
        for source in (response.get("sources") or [])
        if source.get("citation_id") is not None
    }
    passages = []
    for index, chunk in enumerate(selected_chunks, start=1):
        page_numbers = chunk.get("page_numbers") or []
        if not page_numbers and chunk.get("page_number") is not None:
            page_numbers = [chunk["page_number"]]
        raw_heading = chunk.get("section_heading")
        clean_heading = (
            " ".join(unicodedata.normalize("NFKC", str(raw_heading)).split())
            if raw_heading
            else None
        )
        entry = {
            "citation_id": index,
            "file_name": chunk.get("file_name") or "Unknown source",
            "section_heading": clean_heading,
            "page_number": page_numbers[0] if page_numbers else None,
            "methods": chunk.get("retrieval_methods") or ["dense"],
            "used_in_answer": (
                (chunk.get("chunk_id") in cited_ids)
                if cited_ids
                else (index in cited_indices)
            ),
        }
        for key in ("cross_encoder_score", "rerank_score", "faiss_score", "bm25_score"):
            val = chunk.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                entry[key] = round(float(val), 4)
        passages.append(entry)

    generation_ms = max(0.0, total_ms - retrieval_ms)
    return {
        "intent": query_analysis.get("intent", "general"),
        "key_concepts": query_analysis.get("key_concepts", []),
        "information_requirements": query_analysis.get("information_requirements", []),
        "facets": facets,
        "documents_searched": documents_searched,
        "candidate_k": candidate_k,
        "total_candidates_retrieved": total_candidates,
        "selected_count": len(selected_chunks),
        "retrieval_mode": "Hybrid (FAISS + BM25) · Cross-Encoder Rerank",
        "verification_status": response.get("verification_status")
        or ("verified" if response.get("answer_verified") else "unverified"),
        "timings": {
            "retrieval_ms": round(retrieval_ms, 1),
            "generation_ms": round(generation_ms, 1),
            "total_ms": round(total_ms, 1),
        },
        "passages": passages,
    }



def _resolve_followup_question(
    question: str,
    conversation_history: list[dict[str, str]],
) -> tuple[str, str]:
    """Resolve explicit follow-up references against the previous user turn.

    Returns ``(retrieval_question, generation_question)`` so retrieval searches
    the clean prior question without wrapper words interfering with facet splits.
    """
    if not conversation_history:
        return question, question
    cleaned = question.strip()
    is_followup = bool(
        re.search(
            r"\b(?:above|previous|last|prior|earlier)\s+(?:question|query|answer|response|one)\b"
            r"|^\s*(?:please\s+)?(?:explain|clarify|elaborate|give\s+(?:a\s+)?(?:clear|better|more|detailed)\s+explanation)\s*"
            r"(?:more|further|again|in\s+detail|for\s+(?:that|it|this|above)|about\s+(?:that|it|this))?[.?!'\s]*$",
            cleaned,
            re.I,
        )
    )
    if not is_followup:
        return question, question
    for message in reversed(conversation_history):
        if message.get("role") == "user":
            prev = str(message.get("content") or "").strip()
            if prev and prev.casefold() != cleaned.casefold():
                return prev, f"Provide a clear, detailed explanation for: {prev}"
    return question, question


_GENERIC_COMPARISON_WORDS = {
    "compare", "comparison", "difference", "differences", "between",
    "distinguish", "versus", "vs", "what", "whats", "s", "are", "is",
    "the", "these", "those", "this", "them", "selected", "given", "uploaded",
    "chosen", "both", "all", "two", "three", "four", "five", "six", "seven",
    "tell", "show", "explain", "give", "me", "list", "research",
    "project", "projects", "paper", "papers", "document", "documents",
    "doc", "docs", "file", "files", "model", "models", "system", "systems",
    "approach", "approaches", "and", "or", "of", "in", "on", "for", "their",
    "main", "key", "used", "use", "across",
}


def _is_generic_comparison(query: str) -> bool:
    tokens = set(re.findall(r"[a-z0-9]+", query.casefold()))
    return not (tokens - _GENERIC_COMPARISON_WORDS)


def _comparison_focus_query(query: str) -> tuple[str, bool]:
    """Return ``(retrieval_query, is_generic)`` without comparison boilerplate."""
    if _is_generic_comparison(query):
        return "abstract introduction overview purpose goal framework", True
    lower = query.casefold()
    # Keep intent keywords clean (no "compare"/"uploaded papers") so
    # select_passages applies overview/methods/results/existing/future preferences properly.
    if re.search(r"\b(aims?|objectives?|goals?|purposes?|contributions?|summary|summarize|overview)\b", lower):
        return "abstract objectives contributions introduction overview purpose goal", False
    if re.search(r"\b(research\s+gaps?|gaps?|limitations?|weaknesses?)\b", lower):
        return "research gap limitations challenges future work future scope conclusion", False
    if re.search(r"\b(problems?|challenges?|issues?)\b", lower):
        return "abstract introduction problem motivation challenge limitation research gap", False
    if re.search(r"\b(datasets?|benchmarks?|corpora|corpus|tools?|metrics?)\b", lower) and not re.search(
        r"\b(results?|findings?|outcomes?|accuracy|performance|evidence)\b", lower
    ):
        return "datasets benchmarks tools metrics evaluation setup experiments tasks", False
    if re.search(r"\b(results?|findings?|outcomes?|performance|accuracy|scores?|evidence|more effective|strongest)\b", lower):
        return "results findings evaluation experiments performance accuracy comparison", False
    if re.search(r"\b(architectur\w*)\b", lower):
        return "architecture model framework design system modules overview methodology", False
    if re.search(r"\b(methodolog\w*|methods?|approach\w*|techniqu\w*|framework|pipeline|implementation|training|workflow)\b", lower):
        return (
            "methodology method proposed approach model architecture system modules "
            "evaluation strategies experimental setup training framework",
            False,
        )
    if re.search(r"\b(future|next steps?|enhancements?|scope)\b", lower):
        return "future scope future work enhancements improvements conclusion", False
    cleaned = " ".join(
        tok for tok in re.findall(r"[a-z0-9]+", lower)
        if tok not in _GENERIC_COMPARISON_WORDS
    )
    return (cleaned or "abstract introduction overview purpose goal framework"), not bool(cleaned)


def _select_ordinal_document(question: str, documents: list[dict]) -> list[dict]:
    """Narrow documents when the user asks using only the first/second/third document."""
    if len(documents) < 2:
        return documents
    ordinals = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4, "last": -1}
    match = re.search(
        r"\b(?:only|just|from)\s+(?:the\s+)?(first|second|third|fourth|fifth|last)\s+(?:document|doc|paper|file|pdf)\b",
        question,
        re.I,
    )
    if not match:
        return documents
    idx = ordinals[match.group(1).casefold()]
    if idx == -1 or idx < len(documents):
        return [documents[idx]]
    return documents


def _documents_matching_subject(subject: str, documents: list[dict]) -> list[dict]:
    """Find selected documents whose indexed chunks contain the requested subject."""
    import json

    target = subject.casefold()
    compact = re.sub(r"[^a-z0-9]+", "", target)
    matches = []
    for doc in documents:
        upload_id = doc.get("upload_id")
        if not upload_id:
            continue
        meta_path = UPLOAD_ROOT / upload_id / "index" / "faiss_metadata.json"
        if not meta_path.is_file():
            continue
        try:
            raw = meta_path.read_text(encoding="utf-8").casefold()
        except OSError:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(target)}(?![a-z0-9])", raw):
            matches.append(doc)
        elif len(compact) >= 4 and compact in re.sub(r"[^a-z0-9]+", "", raw):
            matches.append(doc)
    return matches


@app.post("/ask")
def ask(request: AskRequest):
    import time

    total_start = time.perf_counter()
    try:
        # Step 1: Resolve follow-up references and normalize common typos.
        retrieval_question, generation_question = _resolve_followup_question(
            request.question,
            request.conversation_history,
        )
        normalized_question = normalize_query_text(retrieval_question)
        normalized_generation_question = normalize_query_text(generation_question)
        query_analysis = analyze_query(normalized_question)
        query_analysis["original_query"] = request.question.strip()
        intent = query_analysis["intent"]

        # Step 1b: Clarify genuinely ambiguous standalone questions instead of
        # returning unrelated document summaries.
        resolved_followup = retrieval_question.strip() != request.question.strip()
        if not resolved_followup:
            clarification = detect_ambiguity(normalized_question)
            if clarification:
                response = {
                    "question": request.question.strip(),
                    "answer": clarification,
                    "sources": [],
                    "model": read_workspace_settings()["answer_model"],
                    "grounded": False,
                    "answer_verified": False,
                    "verification_status": "clarification_needed",
                }
                query_analysis["intent"] = "ambiguous"
                response["retrieval_trace"] = _build_retrieval_trace(
                    query_analysis=query_analysis,
                    facets=[normalized_question.strip()],
                    documents_searched=0,
                    candidate_k=0,
                    total_candidates=0,
                    selected_chunks=[],
                    response=response,
                    retrieval_ms=0.0,
                    total_ms=(time.perf_counter() - total_start) * 1000,
                )
                return response

        # Step 2: Adjust retrieval depth based on query intent.
        candidate_k = (
            40 if intent in {"comparison", "procedure"}
            else 35 if intent in {"summary", "list"}
            else 30
        )

        documents = list_documents()
        if request.selected_upload_ids is not None:
            ids = set(request.selected_upload_ids)
            known = {doc["upload_id"] for doc in documents}
            if not ids or not ids <= known:
                raise HTTPException(status_code=404, detail="Selected documents were not found.")
            documents = [doc for doc in documents if doc["upload_id"] in ids]
        documents = _select_ordinal_document(normalized_question, documents)

        if not documents:
            response = generate_answer(
                normalized_generation_question,
                top_k=request.top_k,
                information_requirements=query_analysis["information_requirements"],
            )
            response["retrieval_trace"] = _build_retrieval_trace(
                query_analysis=query_analysis,
                facets=[normalized_question.strip()],
                documents_searched=0,
                candidate_k=candidate_k,
                total_candidates=0,
                selected_chunks=[],
                response=response,
                retrieval_ms=0.0,
                total_ms=(time.perf_counter() - total_start) * 1000,
            )
            return response

        # Retrieve independently for each explicit part of the question,
        # or per document for multi-document comparisons so smaller papers
        # are never crowded out by larger ones.
        retrieval_start = time.perf_counter()
        facets = question_facets(normalized_question)
        pools = []
        total_candidates = 0
        # Use per-document retrieval only when the user explicitly asks about
        # multiple documents/papers/projects (e.g. "compare these selected projects",
        # "compare the methodologies of all uploaded research papers", "give the aims
        # of all projects"). Concept comparisons ("dense retrieval vs BM25 vs hybrid
        # retrieval") use normal cross-collection hybrid retrieval so only relevant
        # passages are selected.
        per_doc_comparison = (
            len(documents) > 1
            and len(facets) == 1
            and is_document_level_query(normalized_question)
        )
        effective_top_k = (
            max(request.top_k, min(len(documents) * 2, 8))
            if per_doc_comparison and len(documents) == 2
            else max(request.top_k, min(len(documents), 10))
            if per_doc_comparison
            else request.top_k
        )
        pool_final_k = max(24, effective_top_k * 4)

        if per_doc_comparison:
            base_query = facets[0]
            per_doc_k = max(12, effective_top_k * 2)
            focus_query, is_generic = _comparison_focus_query(base_query)
            # For 2 documents, reserve both overview AND focus/methodology evidence.
            # For 3+ documents, run 1 crisp query per document so retrieval stays fast
            # and every selected paper gets an equal slot focused on what was asked.
            if len(documents) == 2:
                if is_generic:
                    sub_queries = [
                        "abstract introduction overview purpose goal framework",
                        "methodology method model architecture tools datasets metrics evaluation",
                    ]
                else:
                    sub_queries = [
                        focus_query,
                        "abstract introduction overview purpose goal framework",
                    ]
            else:
                sub_queries = [focus_query]
            for doc in documents:
                sub_pools = []
                for sq in sub_queries:
                    sp = retrieve_from_collection(
                        query=sq,
                        documents=[doc],
                        candidate_k=candidate_k,
                        final_k=per_doc_k,
                        expand_context=False,
                        hybrid_search=True,
                        use_cross_encoder=True,
                        exclude_instruction_examples=True,
                    )
                    total_candidates += len(sp)
                    sub_pools.append(sp)
                # Filter out non-content/related-work sections using the clean focus query
                # (without "compare") so methods/results/future headings rank accurately.
                filtered_sub_pools = [
                    select_passages([sq], [sp], per_doc_k)
                    for sq, sp in zip(sub_queries, sub_pools)
                ]
                merged_doc_pool = []
                seen_doc_keys = set()
                for idx in range(max((len(sp) for sp in filtered_sub_pools), default=0)):
                    for sp in filtered_sub_pools:
                        if idx >= len(sp):
                            continue
                        chunk = sp[idx]
                        key = chunk.get("chunk_id") or chunk.get("chunk_index") or chunk.get("text")
                        if key not in seen_doc_keys:
                            seen_doc_keys.add(key)
                            merged_doc_pool.append(chunk)
                pools.append(merged_doc_pool)
        else:
            # Carry the primary facet's named subject into pronoun follow-on facets
            # (e.g. "What is Ragas and what dataset does it use?" -> "Ragas what dataset does it use")
            # so retrieval for the second part stays anchored to the same document.
            primary_subjects: list[str] = []
            if len(facets) > 1:
                from src.generation.answer_generator import _extract_question_subjects
                primary_subjects = _extract_question_subjects(facets[0])

            for facet_idx, facet in enumerate(facets):
                query = facet
                if facet_idx > 0 and primary_subjects and re.search(r"\b(?:it|its|they|their|them|this|that)\b", facet, re.I):
                    missing_in_facet = [
                        s for s in primary_subjects
                        if not re.search(rf"\b{re.escape(s)}\b", facet, re.I)
                    ]
                    if missing_in_facet:
                        query = f"{' '.join(missing_in_facet)} {query}"
                if any(
                    term in facet.lower()
                    for term in (
                        "aim", "objective", "purpose", "goal", "about",
                        "describe", "describes", "summary", "summarize", "overview",
                        "why", "needed", "motivation",
                    )
                ):
                    query += " abstract objectives introduction"
                pool = retrieve_from_collection(
                    query=query, documents=documents, candidate_k=candidate_k,
                    final_k=pool_final_k, expand_context=False,
                    hybrid_search=True, use_cross_encoder=True,
                    exclude_instruction_examples=True,
                )
                total_candidates += len(pool)
                pools.append(pool)

        if per_doc_comparison:
            # Each doc pool is already filtered by select_passages and interleaved
            # between overview and methodology/model/tools sub-queries; round-robin
            # directly so re-scoring against a generic query cannot drop methods chunks.
            chunks = []
            seen_keys = set()
            for rank in range(max((len(p) for p in pools), default=0)):
                for pool in pools:
                    if rank >= len(pool):
                        continue
                    chunk = pool[rank]
                    key = chunk.get("chunk_id") or chunk.get("chunk_index") or chunk.get("text")
                    if key not in seen_keys:
                        seen_keys.add(key)
                        chunks.append(chunk)
                        if len(chunks) == effective_top_k:
                            break
                if len(chunks) == effective_top_k:
                    break
            # Group selected excerpts by document so [1],[2] belong to doc A and [3],[4] to doc B.
            doc_order = {str(doc.get("upload_id")): i for i, doc in enumerate(documents)}
            chunks.sort(key=lambda c: doc_order.get(str(c.get("upload_id")), len(doc_order)))
        else:
            chunks = select_passages(
                facets,
                pools,
                effective_top_k,
                balance_documents=(intent == "comparison" and len(documents) > 1),
            )
            # Entity-targeted guarantee for multi-document queries: if the question
            # names an entity (e.g., "ChatGPT", "Self-RAG", "Ragas") that exists in
            # specific selected document(s) but was crowded out of top_k, retrieve
            # from those matching document(s) directly so evidence is never missed.
            if len(documents) > 1:
                from src.generation.answer_generator import (
                    _extract_question_subjects,
                    _has_self_reference,
                    _subject_in_sources,
                )
                extra_chunks = []
                seen_chunk_keys = {
                    (c.get("upload_id"), c.get("chunk_id") or c.get("chunk_index"))
                    for c in chunks
                }
                for subj in _extract_question_subjects(normalized_question):
                    if _subject_in_sources(subj, chunks):
                        continue
                    matching_docs = _documents_matching_subject(subj, documents)
                    if not matching_docs:
                        continue
                    targeted = retrieve_from_collection(
                        query=f"{subj} {normalized_question}",
                        documents=matching_docs,
                        candidate_k=candidate_k,
                        final_k=min(4, len(matching_docs) * 2),
                        expand_context=False,
                        hybrid_search=True,
                        use_cross_encoder=True,
                        exclude_instruction_examples=True,
                    )
                    total_candidates += len(targeted)
                    # Prefer a passage that literally mentions the requested subject.
                    subj_hit = next(
                        (c for c in targeted if _subject_in_sources(subj, [c])),
                        targeted[0] if targeted else None,
                    )
                    if subj_hit is not None:
                        ck = (subj_hit.get("upload_id"), subj_hit.get("chunk_id") or subj_hit.get("chunk_index"))
                        if ck not in seen_chunk_keys:
                            seen_chunk_keys.add(ck)
                            extra_chunks.append(subj_hit)
                # Also ensure a project-proposal/review document is present when the user
                # compares "our proposed system" / "our project" against named papers.
                if (
                    _has_self_reference(normalized_question)
                    and not any(
                        "context-aware rag" in str(c.get("text") or "").casefold()
                        or "proposed system" in str(c.get("text") or "").casefold()
                        for c in chunks + extra_chunks
                    )
                ):
                    proj_docs = _documents_matching_subject("proposed system", documents)
                    if proj_docs:
                        proj_hits = retrieve_from_collection(
                            query="abstract methodology proposed system",
                            documents=proj_docs[:1],
                            candidate_k=candidate_k,
                            final_k=2,
                            expand_context=False,
                            hybrid_search=True,
                            use_cross_encoder=True,
                            exclude_instruction_examples=True,
                        )
                        total_candidates += len(proj_hits)
                        if proj_hits:
                            ck = (proj_hits[0].get("upload_id"), proj_hits[0].get("chunk_id") or proj_hits[0].get("chunk_index"))
                            if ck not in seen_chunk_keys:
                                seen_chunk_keys.add(ck)
                                extra_chunks.append(proj_hits[0])
                if extra_chunks:
                    chunks = chunks + extra_chunks
                    effective_top_k = len(chunks)
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

        # Step 4: Generate the grounded answer.
        settings = read_workspace_settings()
        response = generate_answer(
            normalized_generation_question,
            top_k=effective_top_k,
            model=settings["answer_model"],
            verifier_model=settings["verifier_model"],
            retrieved_chunks=chunks,
            information_requirements=query_analysis["information_requirements"],
        )
        total_ms = (time.perf_counter() - total_start) * 1000
        response["retrieval_trace"] = _build_retrieval_trace(
            query_analysis=query_analysis,
            facets=facets,
            documents_searched=len(documents),
            candidate_k=candidate_k,
            total_candidates=total_candidates,
            selected_chunks=chunks,
            response=response,
            retrieval_ms=retrieval_ms,
            total_ms=total_ms,
        )
        return response

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except (RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc



@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and index one research paper."""
    original_name = Path(file.filename or "").name
    extension = Path(original_name).suffix.lower()

    if not original_name or extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Supported formats: PDF, DOCX, HTML, HTM, TXT.",
        )

    upload_id = uuid.uuid4().hex
    upload_dir = UPLOAD_ROOT / upload_id
    upload_dir.mkdir(parents=True, exist_ok=False)
    saved_path = upload_dir / f"document{extension}"

    try:
        total_bytes = 0

        with saved_path.open("wb") as output:
            while True:
                block = await file.read(1024 * 1024)
                if not block:
                    break

                total_bytes += len(block)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 20 MB upload limit.",
                    )

                output.write(block)

        if total_bytes == 0:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty.",
            )

        result = process_uploaded_document(
            file_path=saved_path,
            output_dir=upload_dir / "index",
            original_file_name=original_name,
        )
        result["upload_id"] = upload_id
        register_document(upload_id, result)
        return result

    except HTTPException:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise
    except (ValueError, FileNotFoundError) as exc:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise HTTPException(
            status_code=500,
            detail="The uploaded document could not be processed.",
        ) from exc
    finally:
        await file.close()

@app.get("/documents")
def get_documents():
    """Return all successfully uploaded research papers."""
    try:
        documents = [{**doc, "status": doc.get("status", "indexed")} for doc in list_documents()]
        return {
            "total_documents": len(documents),
            "documents": documents,
        }
    except (ValueError, OSError) as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not read the uploaded document registry.",
        ) from exc

@app.post("/ask-upload/{upload_id}")
def ask_uploaded_document(
    upload_id: str,
    request: AskRequest,
):
    """Answer a question using only the selected uploaded paper."""
    # Accept only IDs generated by the upload endpoint.
    if (
        len(upload_id) != 32
        or any(char not in "0123456789abcdef" for char in upload_id)
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid upload ID.",
        )

    index_dir = UPLOAD_ROOT / upload_id / "index"
    index_path = index_dir / "faiss.index"
    metadata_path = index_dir / "faiss_metadata.json"

    if not index_path.is_file() or not metadata_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Uploaded paper not found. Upload it before asking questions.",
        )

    try:
        query_analysis = analyze_query(request.question)
        settings = read_workspace_settings()
        return generate_answer(
            request.question,
            top_k=request.top_k,
            model=settings["answer_model"],
            verifier_model=settings["verifier_model"],
            index_path=str(index_path),
            metadata_path=str(metadata_path),
            information_requirements=query_analysis["information_requirements"],
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    except (RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc


# Workspace endpoints used by the chat interface.
import json
import shutil
import unicodedata
import urllib.request
import urllib.error
from fastapi.responses import FileResponse
from src.ingestion import document_registry

SETTINGS_FILE = Path("data/workspace_settings.json")

def read_workspace_settings():
    defaults = {
        "answer_model": "llama3.2:3b",
        "verifier_model": "llama3.2:3b",
        "top_k": 3,
        "chunking": {"target_words": 180, "min_words": 60,
                     "max_words": 260, "overlap_words": 30},
    }
    if SETTINGS_FILE.is_file():
        try:
            loaded = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                defaults.update(loaded)
        except (OSError, json.JSONDecodeError):
            pass
    return defaults

@app.get("/settings")
def get_settings():
    return read_workspace_settings()

@app.put("/settings")
def put_settings(settings: dict):
    current = read_workspace_settings()
    for key in ("answer_model", "verifier_model"):
        if key in settings:
            if not isinstance(settings[key], str) or not settings[key].strip():
                raise HTTPException(422, detail="Model names must be nonempty.")
            current[key] = settings[key].strip()
    if "top_k" in settings:
        if not isinstance(settings["top_k"], int) or not 1 <= settings["top_k"] <= 10:
            raise HTTPException(422, detail="Sources must be between 1 and 10.")
        current["top_k"] = settings["top_k"]
    # Chunk settings describe the current index configuration.
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return current

@app.get("/models")
def models():
    settings = read_workspace_settings()
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as response:
            names = [item["name"] for item in json.load(response).get("models", [])]
    except (OSError, urllib.error.URLError):
        names = []
    return {"models": names, "answer_model": settings["answer_model"],
            "verifier_model": settings["verifier_model"]}

def find_upload(upload_id):
    if len(upload_id) != 32 or any(c not in "0123456789abcdef" for c in upload_id):
        raise HTTPException(400, detail="Invalid upload ID.")
    doc = next((d for d in list_documents() if d["upload_id"] == upload_id), None)
    if doc is None:
        raise HTTPException(404, detail="Document not found.")
    return doc

@app.get("/documents/{upload_id}")
def document_details(upload_id: str):
    return {"document": {**find_upload(upload_id), "status": "indexed"}}

@app.get("/documents/{upload_id}/file")
def document_file(upload_id: str):
    doc = find_upload(upload_id)
    directory = (UPLOAD_ROOT / upload_id).resolve()
    if directory.parent != UPLOAD_ROOT.resolve():
        raise HTTPException(400, detail="Invalid document directory.")
    files = [f for f in directory.glob("document.*") if f.is_file() and f.resolve().parent == directory]
    if not files:
        raise HTTPException(404, detail="Original file unavailable.")
    return FileResponse(files[0], filename=doc["file_name"], content_disposition_type="inline")

def remove_upload(upload_id):
    doc = find_upload(upload_id)
    directory = (UPLOAD_ROOT / upload_id).resolve()
    if directory.parent != UPLOAD_ROOT.resolve() or (UPLOAD_ROOT / upload_id).is_symlink():
        raise HTTPException(400, detail="Invalid document directory.")
    if directory.exists():
        shutil.rmtree(directory)
    remaining = [d for d in list_documents() if d["upload_id"] != upload_id]
    registry = document_registry.REGISTRY_PATH
    temp = registry.with_suffix(".tmp")
    temp.write_text(json.dumps(remaining, indent=2), encoding="utf-8")
    temp.replace(registry)
    return doc

@app.delete("/documents/{upload_id}")
def delete_document(upload_id: str):
    doc = remove_upload(upload_id)
    return {"deleted": True, "upload_id": upload_id, "file_name": doc["file_name"]}

@app.delete("/documents")
def clear_documents():
    ids = [doc["upload_id"] for doc in list_documents()]
    for upload_id in ids:
        remove_upload(upload_id)
    return {"deleted_count": len(ids)}
