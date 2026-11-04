"""Generate evidence-grounded answers using a local Ollama model."""

import json
import re
import urllib.error
import urllib.request

from src.retrieval import retrieve


DEFAULT_MODEL = "llama3.2:3b"
DEFAULT_VERIFIER_MODEL = "llama3.1:8b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_INDEX_PATH = "data/processed/chunks_faiss.index"
DEFAULT_METADATA_PATH = "data/processed/chunks_faiss_metadata.json"

INSUFFICIENT_EVIDENCE = (
    "I couldn't find enough relevant evidence in the available documents "
    "to answer this question reliably."
)


def _build_source(chunk: dict, index: int) -> dict:
    """Convert chunk metadata into a user-facing source record."""
    page_numbers = chunk.get("page_numbers") or []
    if not page_numbers and chunk.get("page_number") is not None:
        page_numbers = [chunk["page_number"]]

    sections = chunk.get("section_headings") or []
    if not sections and chunk.get("section_heading"):
        sections = [chunk["section_heading"]]

    return {
        "citation_id": index,
        "file_name": chunk.get("file_name") or "Unknown source",
        "page_numbers": page_numbers,
        "sections": sections,
        "chunk_id": chunk.get("chunk_id"),
        "document_id": chunk.get("document_id"),
        "text": chunk.get("text") or chunk.get("context_text") or "",
    }


def _call_ollama(
    prompt: str,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = 180,
) -> str:
    """Call Ollama's local generation API."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},
    }

    request = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(
            "Could not connect to Ollama. Ensure the Ollama server is running."
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Ollama returned invalid JSON.") from exc

    answer = result.get("response", "").strip()
    if not answer:
        raise RuntimeError("Ollama returned an empty response.")
    return answer


def _application_citation_groups(
    sentence: str,
    valid_source_ids: set[int],
) -> list[list[int]]:
    """Return only citation groups that refer to this answer's retrieved sources.

    Research papers often contain their own numeric bibliography references,
    such as [11] or [46]. Those are not application citations. They are ignored
    here; a sentence still needs at least one valid application citation.
    A mixed group such as [1, 46] is not accepted as an application citation.
    """
    citation_pattern = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
    valid_groups = []

    for match in citation_pattern.finditer(sentence):
        cited_ids = [
            int(value.strip())
            for value in match.group(1).split(",")
        ]
        if cited_ids and all(
            source_id in valid_source_ids for source_id in cited_ids
        ):
            valid_groups.append(cited_ids)

    return valid_groups
def _is_citation_only(sentence: str) -> bool:
    """Identify standalone application citation markers."""
    return bool(
        re.fullmatch(
            r"(?:\[\d+(?:\s*,\s*\d+)*\]\s*)+",
            sentence.strip(),
        )
    )

def _validate_citations(answer: str, valid_source_ids: set[int]) -> bool:
    """Check that every factual answer sentence has an application citation."""
    if not isinstance(answer, str) or not answer.strip():
        return False

    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer.strip())

    for sentence in sentences:
        sentence = sentence.strip()
        if (
            not sentence
            or sentence.startswith("#")
            or _is_citation_only(sentence)
        ):
            continue

        # Bibliography references from the paper (for example, [46]) are
        # ignored, but they cannot satisfy the application's citation rule.
        if not _application_citation_groups(sentence, valid_source_ids):
            return False

    return True


def _verify_citation_support(
    answer: str,
    sources: list[dict],
    model: str = DEFAULT_VERIFIER_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    feedback: list[str] | None = None,
) -> bool:
    """Check each cited sentence against its cited passages."""
    if not isinstance(answer, str) or not answer.strip():
        return False

    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer.strip())
    source_map = {
        source["citation_id"]: source.get("text", "")
        for source in sources
    }
    valid_source_ids = set(source_map)

    for sentence in sentences:
        sentence = sentence.strip()
        if (
            not sentence
            or sentence.startswith("#")
            or _is_citation_only(sentence)
        ):
            continue

        citation_groups = _application_citation_groups(
            sentence,
            valid_source_ids,
        )
        if not citation_groups:
            return False

        cited_ids = {
            source_id
            for group in citation_groups
            for source_id in group
        }

        cited_evidence = "\n\n".join(
            f"Source [{source_id}]:\n{source_map[source_id]}"
            for source_id in sorted(cited_ids)
        )

        prompt = f"""You are checking whether one answer sentence is entailed by its cited source text.

Do not judge whether the answer uses the same wording. Judge whether it preserves the meaning.

ANSWER SENTENCE:
{sentence}

CITED SOURCE TEXT:
{cited_evidence}

Important evidence-checking instructions:
- Read the entire cited passage before deciding.
- A paraphrase is supported when the passage states the same fact using different wording.
- References such as "the documents" can refer to documents returned by the retrieval component when the passage establishes that context.
- Keep the subject of each action exact. Do not confuse the retrieval component, the generator, and the complete RAG model.
- Keep the order of events exact. "Once retrieval had collapsed" means after the collapse occurred.
- Do not require a claim to use the word "explicitly" or repeat the source verbatim.
- Do not reject a claim merely because it combines directly connected clauses from the same passage.
- Resolve pronouns and references using the local context in the cited passage.
- Reject only if a factual part is absent, contradicted, changes the responsible subject, changes event order, or adds an unsupported cause or conclusion.

Return exactly one token:
SUPPORTED
UNSUPPORTED
UNCERTAIN
"""

        try:
            raw_verdict = _call_ollama(
                prompt=prompt,
                model=model,
                base_url=ollama_url,
            ).strip().upper()
            print("SEMANTIC VERIFIER RAW RESPONSE:", repr(raw_verdict))

            verdict_match = re.search(
                r"\b(SUPPORTED|UNSUPPORTED|UNCERTAIN)\b",
                raw_verdict,
            )
            verdict = verdict_match.group(1) if verdict_match else "UNCERTAIN"
        except RuntimeError as exc:
            if feedback is not None:
                feedback.append(str(exc))
            return False

        if verdict != "SUPPORTED":
            if feedback is not None:
                feedback.append(raw_verdict)
            return False

    return True


def _build_prompt(question: str, chunks: list[dict]) -> str:
    """Build an evidence-grounded prompt with claim-level citations."""
    evidence_blocks = []

    for index, chunk in enumerate(chunks, start=1):
        source = _build_source(chunk, index)
        passage = chunk.get("text") or chunk.get("context_text") or ""
        location = source["file_name"]

        if source["page_numbers"]:
            pages = ", ".join(str(page) for page in source["page_numbers"])
            location += f" | page(s): {pages}"
        if source["sections"]:
            location += " | section(s): " + ", ".join(source["sections"])

        evidence_blocks.append(
            f"[{index}] Source: {location}\nEvidence:\n{passage}"
        )

    evidence = "\n\n".join(evidence_blocks)

    return f"""You are a careful academic research assistant.

Answer the user's question using only the retrieved evidence.

CORE RULE:
The retrieved passages are your only source of factual information.
Do not use outside knowledge, assumptions, or invented explanations.

EVIDENCE AND CLAIM RULES:
1. Answer the specific question directly.
2. Every factual claim must be supported by retrieved evidence and followed by an inline citation.
3. Use only the citation identifiers assigned to the evidence, such as [1] or [1, 2].
4. Each citation must support the complete claim immediately preceding it.
5. Prefer short, atomic sentences. Separate claims about different components or outcomes.
6. Do not combine findings from different experiments, sections, examples, or tasks unless the paper connects them.
7. Never invent cause-and-effect relationships.
8. Keep findings within the task or experimental context described in the evidence.
9. Distinguish reported findings from possible explanations and preserve the authors' certainty.
10. Preserve technical terminology, component ownership, and temporal relationships.
11. A faithful paraphrase is allowed; do not copy source wording unnecessarily.
12. Preserve the exact models and baselines being compared.
13. If the evidence says both model variants outperform a baseline, name both variants explicitly.
14. Do not replace a specific comparison with a broader or ambiguous statement.
15. Keep benchmark metrics and human-evaluation judgments separate.
16. Do not describe improvement on a benchmark metric as improved factuality unless the paper explicitly makes that connection.
17. When reporting factuality, use the paper's human-evaluation findings and preserve the reported percentages.
18. Do not use retrieval accuracy or classification accuracy as evidence of improved factuality unless the paper explicitly establishes that relationship.
19. Preserve the exact modality and level of certainty used by the authors.
20. Do not change "can" or "may" into definite actions such as "does", "draws", or "uses".
21. Do not introduce mechanisms or operations that the cited passage does not explicitly describe.
22. If a claim is only partially supported, narrow it to what the evidence establishes.
23. Do not reproduce the paper's bibliography citation numbers (for example, [11] or [46]).
    Use only the application's source citations shown in the evidence block.

COMPONENT ATTRIBUTION:
24. Preserve the exact component responsible for each action or result.
25. Keep the retriever, generator, and complete RAG model distinct.
26. Do not assign the generator's behavior to the retriever, or the model-level result to the generator.

TEMPORAL PRESERVATION:
27. Preserve the order and timing of events.
28. "Once retrieval had collapsed" means after retrieval collapse; do not change that relationship.
29. Do not reverse, collapse, or invent temporal relationships.

COMPLETENESS:
30. Include all directly relevant outcomes explicitly described in the retrieved evidence.
31.Present distinct component behaviors and model-level results in separate sentences.
32.Do not omit a relevant supported outcome merely to be brief.

CITATION AND ABSTENTION:
33. Consider all retrieved passages, but use only those relevant to the question.
34. Do not invent citation IDs, page numbers, section names, statistics, or findings.
35. If evidence is contradictory, explain the contradiction with citations.
36. If the retrieved evidence is insufficient, say so rather than guessing.
37. Do not claim that the entire paper lacks information merely because the retrieved passages do not contain it.

FINAL CHECK:
- Every factual sentence has a citation.
- Each citation supports the complete sentence.
- Component attribution and event order are correct.
- No unsupported causal explanation or outside fact has been added.
- All relevant supported outcomes have been included.
- When a source compares multiple model variants with a baseline, name every variant explicitly.
- Do not replace a comparison involving named variants with a broad comparison such as "RAG outperforms BART."
- Preserve the exact task and metric associated with each comparison.
- Do not use FEVER classification accuracy or retrieval statistics as evidence of improved factuality compared with BART.

QUESTION:
{question}

RETRIEVED EVIDENCE:
{evidence}  

Write a concise answer using only the retrieved evidence. Use separate sentences for separate findings.
"""


def _is_explicit_abstention(answer: str) -> bool:
    """Recognize clear statements that retrieved evidence is insufficient."""
    if not isinstance(answer, str) or not answer.strip():
        return False

    abstention_patterns = [
        r"\bnot explicitly stated in the retrieved evidence\b",
        r"\bnot specified in the retrieved evidence\b",
        r"\bnot provided in the retrieved evidence\b",
        r"\bnot found in the retrieved evidence\b",
        r"\bthe retrieved evidence is insufficient\b",
        r"\bthere is not enough evidence to answer\b",
        r"\bthere is no (?:direct )?(?:information|mention)\b.*\bin the retrieved evidence\b",
        r"\bno information\b.*\bin the retrieved evidence\b",
        r"\bthe retrieved evidence\b.*\bdoes not (?:provide|contain|mention|state|include)\b",
    ]

    return any(
        re.search(pattern, answer, re.IGNORECASE)
        for pattern in abstention_patterns
    )


def generate_answer(
    question: str,
    top_k: int = 5,
    candidate_k: int = 30,
    use_cross_encoder: bool = True,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    index_path: str = DEFAULT_INDEX_PATH,
    metadata_path: str = DEFAULT_METADATA_PATH,
) -> dict:
    """Retrieve evidence from the selected index and generate an answer."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
    ):
        raise ValueError("top_k must be a positive integer.")

    if (
        not isinstance(candidate_k, int)
        or isinstance(candidate_k, bool)
        or candidate_k < 1
    ):
        raise ValueError("candidate_k must be a positive integer.")

    if candidate_k < top_k:
        raise ValueError("candidate_k must be greater than or equal to top_k.")

    if not isinstance(use_cross_encoder, bool):
        raise ValueError("use_cross_encoder must be a boolean.")

    chunks = retrieve(
        question,
        index_path=index_path,
        metadata_path=metadata_path,
        candidate_k=candidate_k,
        final_k=top_k,
        expand_context=False,
        context_neighbors=1,
        hybrid_search=True,
        use_cross_encoder=use_cross_encoder,
    )

    if not chunks:
        return {
            "question": question,
            "answer": INSUFFICIENT_EVIDENCE,
            "sources": [],
            "model": model,
            "grounded": False,
        }

    sources = [
        _build_source(chunk, index)
        for index, chunk in enumerate(chunks, start=1)
    ]

    prompt = _build_prompt(question, chunks)
    answer = _call_ollama(
        prompt=prompt,
        model=model,
        base_url=ollama_url,
    )

    print("RAW GENERATED ANSWER:", repr(answer))

    if _is_explicit_abstention(answer):
        print("EXPLICIT ABSTENTION DETECTED")
        return {
            "question": question,
            "answer": INSUFFICIENT_EVIDENCE,
            "sources": sources,
            "model": model,
            "grounded": False,
        }

    valid_source_ids = {source["citation_id"] for source in sources}
    print("VALID SOURCE IDS:", valid_source_ids)

    citations_valid = _validate_citations(answer, valid_source_ids)

    # Retry once when citations are missing or malformed.
    if not citations_valid:
        repair_prompt = f"""You are correcting an answer using only the supplied evidence.

ORIGINAL QUESTION AND RETRIEVED EVIDENCE:
{prompt}

PREVIOUS ANSWER:
{answer}

Rewrite the answer so that:
- Every factual sentence ends with a valid inline citation.
- Use only these citation IDs: {sorted(valid_source_ids)}.
- Preserve every directly supported finding.
- Remove unsupported, speculative, or contradictory claims.
- Keep the retriever, generator, and complete RAG model distinct.
- Keep different component behaviors and model-level outcomes in separate sentences.
- Preserve temporal order and the authors' level of certainty.
- Preserve the source's exact modality. Do not turn "can predict" into "draws" or another stronger claim.
- Do not introduce mechanisms or operations absent from the cited evidence.
- Do not reproduce paper bibliography references such as [11] or [46].
- Use only application source citations: {sorted(valid_source_ids)}.
- Do not add outside knowledge or new findings.
- If the evidence is insufficient, say so clearly.
- Preserve the exact model variants and baselines in every comparison.
- When the source says both variants outperform a baseline, name both variants explicitly.
- Keep benchmark metrics, human-rated factuality, retrieval accuracy, and classification accuracy separate.
- Do not describe a metric improvement as a factuality improvement unless the source explicitly does so.
- Preserve the exact human-evaluation percentages and comparison.
- When a source compares multiple model variants with a baseline, name every variant explicitly.
- Do not replace a comparison involving named variants with a broad comparison such as "RAG outperforms BART."
- Preserve the exact task and metric associated with each comparison.
- Do not use FEVER classification accuracy or retrieval statistics as evidence of improved factuality compared with BART.

Return only the corrected answer.
"""

        answer = _call_ollama(
            prompt=repair_prompt,
            model=model,
            base_url=ollama_url,
        )
        print("REPAIRED ANSWER:", repr(answer))

        if _is_explicit_abstention(answer):
            print("EXPLICIT ABSTENTION DETECTED AFTER REPAIR")
            return {
                "question": question,
                "answer": INSUFFICIENT_EVIDENCE,
                "sources": sources,
                "model": model,
                "grounded": False,
            }

    citations_valid = _validate_citations(answer, valid_source_ids)

    print("CITATIONS VALID:", citations_valid)

    citation_support_valid = False

    if citations_valid:
        verifier_feedback = []

        citation_support_valid = _verify_citation_support(
            answer,
            sources,
            model=DEFAULT_VERIFIER_MODEL,
            ollama_url=ollama_url,
            feedback=verifier_feedback,
        )

        # Make one correction attempt if semantic verification fails.
        if not citation_support_valid and verifier_feedback:
            correction_prompt = f"""You are correcting an answer that failed evidence verification.

ORIGINAL QUESTION:
{question}

PREVIOUS ANSWER:
{answer}

VERIFIER FEEDBACK:
{"".join(verifier_feedback)}

RETRIEVED EVIDENCE:
{prompt}

CORRECTION RULES:
- Correct only claims identified as unsupported or uncertain.
- Preserve every claim that is already supported.
- Use only facts explicitly supported by the retrieved evidence.
- Preserve exact model variants, baselines, tasks, and metrics.
- Keep benchmark performance separate from human-rated factuality.
- Do not confuse classification accuracy or retrieval statistics with factuality.
- Every factual sentence must end with a valid application citation.
- When splitting a supported sentence into multiple sentences, repeat its original citation IDs at the end of each resulting sentence.
- Never remove a valid citation from a supported claim.
- Use only these citation IDs: {sorted(valid_source_ids)}.
- Do not introduce outside knowledge or new findings.
- If a claim cannot be corrected using the evidence, remove it.
- If the evidence cannot answer the question, clearly abstain.

Return only the corrected answer.
"""

            corrected_answer = _call_ollama(
                prompt=correction_prompt,
                model=model,
                base_url=ollama_url,
            )

            print("SEMANTICALLY CORRECTED ANSWER:", repr(corrected_answer))

            if _is_explicit_abstention(corrected_answer):
                print("SEMANTIC CORRECTION RESULTED IN ABSTENTION")
                return {
                    "question": question,
                    "answer": INSUFFICIENT_EVIDENCE,
                    "sources": sources,
                    "model": model,
                    "grounded": False,
            }
            else:
                corrected_citations_valid = _validate_citations(
                    corrected_answer,
                    valid_source_ids,
                )

                if corrected_citations_valid:
                    corrected_support_valid = _verify_citation_support(
                        corrected_answer,
                        sources,
                        model=DEFAULT_VERIFIER_MODEL,
                        ollama_url=ollama_url,
                    )

                    if corrected_support_valid:
                        answer = corrected_answer
                        citations_valid = True
                        citation_support_valid = True
                    else:
                        citation_support_valid = False
                else:
                    citation_support_valid = False

    answer_verified = citations_valid and citation_support_valid

    print("CITATIONS VALID:", citations_valid)
    print("CITATION SUPPORT VALID:", citation_support_valid)

    if not answer_verified:
        answer = (
            "I couldn't verify the answer's inline citations. "
            "The generated response may contain unsupported or "
            "uncited statements, so I cannot present it as verified."
        )

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "model": model,
        "grounded": answer_verified,
    }
