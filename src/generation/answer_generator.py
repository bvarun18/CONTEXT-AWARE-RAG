"""Generate evidence-grounded answers using a local Ollama model."""

import os
import json

import re
import time

import urllib.error

import urllib.request

from src.retrieval import retrieve


DEFAULT_MODEL = os.getenv("RAG_ANSWER_MODEL", "llama3.2:3b")

DEFAULT_VERIFIER_MODEL = os.getenv("RAG_VERIFIER_MODEL", DEFAULT_MODEL)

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

    import unicodedata

    sections = [
        " ".join(unicodedata.normalize("NFKC", str(s)).split())
        for s in (chunk.get("section_headings") or [])
        if str(s).strip()
    ]

    raw_heading = chunk.get("section_heading")
    clean_heading = (
        " ".join(unicodedata.normalize("NFKC", str(raw_heading)).split())
        if raw_heading
        else None
    )

    if not sections and clean_heading:

        sections = [clean_heading]

    raw_text = unicodedata.normalize("NFKC", str(chunk.get("text") or chunk.get("context_text") or ""))
    # Repair PDF line-wrap hyphenation (e.g. "mem- ory" -> "memory") while
    # preserving true hyphens like "non-parametric" or "open-domain".
    clean_text = re.sub(r"([A-Za-z])-\s+([a-z])", r"\1\2", raw_text)

    source = {

        "citation_id": index,

        "file_name": chunk.get("file_name") or "Unknown source",

        "page_numbers": page_numbers,
        "page_number": page_numbers[0] if page_numbers else None,
        "upload_id": chunk.get("upload_id") or chunk.get("document_id"),
        "section_heading": clean_heading,

        "sections": sections,

        "chunk_id": chunk.get("chunk_id"),

        "document_id": chunk.get("document_id"),

        "text": clean_text,

    }

    for score_key in ("cross_encoder_score", "rerank_score", "faiss_score"):
        raw_score = chunk.get(score_key)
        if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
            source["score"] = float(raw_score)
            break

    if isinstance(chunk.get("retrieval_methods"), list):
        source["retrieval_methods"] = chunk["retrieval_methods"]
    for detail_key in ("cross_encoder_score", "rerank_score", "faiss_score", "bm25_score"):
        value = chunk.get(detail_key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            source[detail_key] = float(value)

    return source


def _call_ollama(
    prompt: str,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = 180,
    num_predict: int | None = None,
) -> str:
    """Call Ollama's local generation API and log request duration."""

    options: dict = {"temperature": 0.1}
    if num_predict is not None:
        options["num_predict"] = num_predict

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": options,
    }

    request = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start_time = time.perf_counter()

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))

    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(
            "Could not connect to Ollama. Ensure the Ollama server is running."
        ) from exc

    except json.JSONDecodeError as exc:
        raise RuntimeError("Ollama returned invalid JSON.") from exc

    finally:
        elapsed = time.perf_counter() - start_time
        print(
            f"[OLLAMA TIMING] Model: {model} | "
            f"Duration: {elapsed:.2f} seconds"
        )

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

def _is_heading_only(text: str) -> bool:
    """Identify standalone Markdown headings, section labels, and list lead-ins."""
    text = text.strip()

    text = re.sub(r"^(?:[-*+•]\s+)?", "", text)
    text = re.sub(r"^#{1,6}\s*", "", text)

    if text.startswith("**") and text.endswith("**"):
        text = text[2:-2].strip()
    elif text.startswith("__") and text.endswith("__"):
        text = text[2:-2].strip()

    return bool(
        re.fullmatch(r"[A-Z][^.!?]{0,159}:\s*", text)
        or re.fullmatch(
            r"[\w .\-()]{1,120}\.(?:pdf|docx?|html?|txt|md|pptx?):\s*",
            text,
            re.I,
        )
    )
def _split_answer_sentences(answer: str) -> list[str]:
    """Split answer sentences without separating trailing citations or abbreviations."""
    protected = answer.strip()
    abbreviations = (
        r"\b(?:e\.g|i\.e|et al|Fig|Figs|Eq|Eqs|vs|Dr|Mr|Mrs|Ms|Prof|No|Ref|Sec|Ch|pp|cf)\."
    )
    placeholder = "<ABBR_DOT>"
    protected = re.sub(
        abbreviations,
        lambda match: match.group(0)[:-1] + placeholder,
        protected,
        flags=re.IGNORECASE,
    )
    parts = re.split(
        r"(?<!\d[.!?])(?<=[.!?])\s+(?!\s*\[\d)"
        r"|\n+(?!\s*\[\d)",
        protected,
    )
    return [part.replace(placeholder, ".") for part in parts if part.strip()]


def _remove_duplicate_sentences(answer: str) -> str:
    """Remove duplicate claims while preserving the first occurrence and citation."""
    if not isinstance(answer, str) or not answer.strip():
        return answer

    sentences = _split_answer_sentences(answer)
    seen = set()
    unique_sentences = []

    for sentence in sentences:
        cleaned = re.sub(
            r"\[(?:\d+(?:\s*,\s*\d+)*)\]",
            "",
            sentence,
        )

        normalized = re.sub(
            r"\s+",
            " ",
            cleaned.strip(),
        ).casefold()

        if not normalized:
            continue

        if normalized in seen:
            continue

        seen.add(normalized)
        unique_sentences.append(sentence.strip())

    return "\n\n".join(unique_sentences)


def _remove_rejected_sentences(
    answer: str,
    feedback: list[str],
) -> str:
    """Remove sentences explicitly rejected by semantic verification."""
    if not isinstance(answer, str) or not answer.strip():
        return answer

    rejected_sentences = set()

    for item in feedback:
        match = re.search(
            r"Sentence \d+:\s*(.*?)\s*\nVERDICT:\s*(?:UNSUPPORTED|UNCERTAIN)",
            item,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if match:
            rejected = re.sub(
                r"\s+",
                " ",
                match.group(1).strip(),
            ).casefold()

            rejected_sentences.add(rejected)

    if not rejected_sentences:
        return answer

    remaining_sentences = []

    for sentence in _split_answer_sentences(answer):
        normalized = re.sub(
            r"\s+",
            " ",
            sentence.strip(),
        ).casefold()

        if normalized not in rejected_sentences:
            remaining_sentences.append(sentence.strip())

    return "\n\n".join(remaining_sentences)

def _remove_repeated_question_prefix(answer: str, question: str) -> str:
    """Remove an opening line that exactly repeats the original question."""
    lines = answer.strip().splitlines()

    if not lines:
        return answer

    first_line = lines[0].strip()

    normalize = lambda text: re.sub(
        r"\s+", " ", text.strip().rstrip("?").casefold()
    )

    if normalize(first_line) == normalize(question):
        return "\n".join(lines[1:]).strip()

    return answer
def _clean_generated_answer(answer: str, question: str) -> str:
    """Remove model-generated wrappers and commentary without changing claims."""
    if not isinstance(answer, str) or not answer.strip():
        return answer

    # Some models escape Markdown markers in their response.
    answer = re.sub(r"\\([*_#])", r"\1", answer)
    answer = re.sub(
        r"^\s*(?:here (?:is|are)|here's) (?:the |an? )?"
        r"(?:answers?|response)(?: to (?:the|your) questions?)?\s*[:.!]?\s*",
        "", answer, flags=re.I,
    ).strip()
    answer = re.sub(
        r"^\s*(?:here is|here's)\s+(?:the\s+)?"
        r"(?:corrected\s+)?answer\s*:\s*",
        "",
        answer,
        flags=re.IGNORECASE,
    ).strip()

    answer = re.sub(
        r"\n\s*Note\s*:.*$",
        "",
        answer,
        flags=re.IGNORECASE | re.DOTALL,
    ).strip()

    answer = _remove_repeated_question_prefix(answer, question)

    return answer


def _remove_uncited_intro_before_heading(answer: str) -> str:
    """Remove a generic uncited introduction before a structured answer."""
    if not isinstance(answer, str) or not answer.strip():
        return answer

    paragraphs = re.split(r"\n\s*\n", answer.strip(), maxsplit=1)

    if len(paragraphs) < 2:
        return answer

    first_paragraph, remaining = paragraphs

    has_citation = bool(
        re.search(r"\[\d+(?:\s*,\s*\d+)*\]", first_paragraph)
    )

    next_starts_with_heading = bool(
        re.match(
            r"^\s*(?:#{1,6}\s|(?:\*\*|__)[^*_].*(?:\*\*|__))",
            remaining,
        )
    )

    if not has_citation and next_starts_with_heading:
        return remaining.strip()

    return answer.strip()

def _validate_citations(answer: str, valid_source_ids: set[int]) -> bool:

    """Check that every factual answer sentence has an application citation."""

    if not isinstance(answer, str) or not answer.strip():

        return False

    sentences = _split_answer_sentences(answer)

    for sentence in sentences:

        sentence = sentence.strip()

        if (

            not sentence

            or sentence.startswith("#")

            or _is_citation_only(sentence)
            or _is_heading_only(sentence)

        ):

            continue

        # Bibliography references from the paper (for example, [46]) are

        # ignored, but they cannot satisfy the application's citation rule.

        if not _application_citation_groups(sentence, valid_source_ids):

            return False

    return True


def _parse_verifier_verdict(response: str, allowed: tuple[str, ...]) -> str | None:
    """Accept a standalone verdict with optional explanation, rejecting conflicts."""
    pattern = re.compile(
        r"(?:FINAL\s+)?(?:VERDICT\s*:\s*)?(" + "|".join(map(re.escape, allowed)) + r")[.!]?",
        re.I,
    )
    lines = [line.strip() for line in response.splitlines() if line.strip()]
    if not lines:
        return None
    matches = [pattern.fullmatch(line) for line in lines]
    verdicts = {match.group(1).upper() for match in matches if match}
    if len(verdicts) != 1 or not (matches[0] or matches[-1]):
        return None
    return verdicts.pop()


_COMMON_CAPITALIZED_WORDS = {
    "table", "figure", "section", "sections", "appendix", "page", "pages",
    "source", "sources", "document", "documents", "paper", "papers", "research",
    "author", "authors", "project", "projects", "study", "studies", "here",
    "key", "note", "notes", "proposed", "method", "methods", "methodology",
    "model", "models", "system", "systems", "framework", "approach", "overview",
    "summary", "conclusion", "results", "evaluation", "future", "introduction",
    "abstract", "the", "this", "these", "those", "both", "however",
    "additionally", "finally", "first", "second", "third", "fourth", "yes", "no",
    "male", "female", "true", "false", "none", "unknown", "module", "modules",
    "part", "step", "steps", "task", "tasks", "query", "queries", "answer",
    "answers", "question", "questions", "context", "retrieval", "generation",
    "augmentation", "embedding", "embeddings", "chunk", "chunks", "chunking",
    "hybrid", "dense", "sparse", "lexical", "semantic", "data", "dataset",
    "datasets", "metric", "metrics", "tool", "tools", "baseline", "baselines",
}


def _ungrounded_proper_nouns(
    sentence: str,
    cited_sources: list[dict],
    question: str = "",
) -> list[str]:
    """Return mid-sentence capitalized proper nouns absent from cited source text."""
    # Remove citations and leading bullet/heading wrappers.
    cleaned = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", sentence)
    cleaned = re.sub(r"^\s*(?:[-*+•]\s+|\d+\.\s+)", "", cleaned).strip()
    cleaned = cleaned.replace("**", "").replace("__", "")
    if not cleaned:
        return []

    reference_parts = []
    for src in cited_sources:
        reference_parts.append(str(src.get("text") or ""))
        reference_parts.append(str(src.get("file_name") or ""))
        reference_parts.append(str(src.get("section_heading") or ""))
        reference_parts.extend(str(s) for s in (src.get("sections") or []))
    ref_text = " ".join(reference_parts).casefold()
    ref_words = set(re.findall(r"[a-z0-9]+", ref_text))
    ref_compact = re.sub(r"[^a-z0-9]+", "", ref_text)

    # Identify proper nouns and mixed-case named entities (e.g., Sri, Mungaonda, ChatGPT, LangChain)
    # absent from the cited source text (never excused just because they appeared in the question).
    missing: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(
        r"(?<![A-Za-z0-9])(?:[A-Z][a-z]{2,}|[A-Za-z]+[A-Z][A-Za-z0-9]*)\b",
        cleaned,
    ):
        start = match.start()
        word = match.group(0)
        is_mixed_case = bool(re.search(r"[a-z][A-Z]", word))
        if not is_mixed_case:
            if start == 0:
                continue
            before = cleaned[:start].rstrip()
            if not before or before[-1] in ".!?;\n(":
                continue
        # Skip degree/abbreviation fragments like "B.Tech" where a single letter + dot precedes.
        if re.search(r"\b[A-Za-z]\.$", cleaned[:start]):
            continue
        low = word.casefold()
        if low in seen or low in _COMMON_CAPITALIZED_WORDS:
            continue
        candidates = {low}
        if low.endswith("ies") and len(low) > 4:
            candidates.add(low[:-3] + "y")
        if low.endswith("es") and len(low) > 4:
            candidates.add(low[:-2])
        if low.endswith("s") and len(low) > 3:
            candidates.add(low[:-1])
        if candidates & ref_words:
            continue
        # Handle hyphenated/joined tokens in OCR or titles (e.g. "BTech" vs "btech").
        if len(low) >= 4 and low in ref_compact:
            continue
        seen.add(low)
        missing.append(word)
    return missing


def _verifier_misread_quote(raw_verdict: str, cited_evidence: str) -> str | None:
    """Return a quoted phrase if the verifier falsely claims it is absent from cited text."""
    if not re.search(
        r"\b(not mentioned|not present|not stated|missing from|absent from|does not mention|doesn't mention)\b",
        raw_verdict,
        re.I,
    ):
        return None
    norm_evidence = " ".join(cited_evidence.casefold().split())
    for match in re.finditer(r'["\']([^"\'\n]{3,60})["\']', raw_verdict):
        phrase = match.group(1).strip()
        norm_phrase = " ".join(phrase.casefold().split())
        if len(norm_phrase) >= 3 and norm_phrase in norm_evidence:
            return phrase
    return None


def _mismatched_filename_citations(
    sentence: str,
    sources: list[dict],
    cited_ids: set[int],
) -> list[int]:
    """Return cited IDs pointing to files not named when a sentence names specific file(s)."""
    if len(cited_ids) < 2:
        return []
    files_by_id = {
        src["citation_id"]: (src.get("file_name") or "").strip()
        for src in sources
        if (src.get("file_name") or "").strip()
    }
    distinct_files = set(files_by_id.values())
    if len(distinct_files) < 2:
        return []

    low = sentence.casefold()
    mentioned_files: set[str] = set()
    for fname in distinct_files:
        f_low = fname.casefold()
        stem = re.sub(r"\.[a-z0-9]{2,5}$", "", f_low)
        # Match full filename ("research paper6.pdf" / "a.pdf") or stems >= 3 chars ("research paper6").
        patterns = [re.escape(f_low)]
        if len(stem) >= 3:
            patterns.append(re.escape(stem))
        # Also match compact/spaced number variants like "paper6" <-> "paper 6".
        compact_match = re.match(r"^research\s+paper\s*(\d+)$", stem)
        if compact_match:
            num = compact_match.group(1)
            patterns.append(rf"paper\s*{num}\b")
        if any(re.search(rf"(?<![a-z0-9]){pat}(?![a-z0-9])", low) for pat in patterns):
            mentioned_files.add(fname)

    if not mentioned_files:
        return []
    cited_files = {files_by_id[cid] for cid in cited_ids if cid in files_by_id}
    # Only flag when the sentence explicitly references named file(s) AND also cites
    # at least one other file not mentioned anywhere in that sentence.
    if not (mentioned_files & cited_files):
        return []
    return sorted(
        cid for cid in cited_ids
        if files_by_id.get(cid) and files_by_id[cid] not in mentioned_files
    )


def _verify_citation_support(
    answer: str,
    sources: list[dict],
    model: str = DEFAULT_VERIFIER_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    feedback: list[str] | None = None,
    question: str = "",
) -> bool:
    """Verify every cited sentence and collect all failed verdicts."""

    if not isinstance(answer, str) or not answer.strip():
        return False

    sentences = _split_answer_sentences(answer)

    source_map = {
        source["citation_id"]: source.get("text", "")
        for source in sources
    }
    source_file_map = {
        source["citation_id"]: source.get("file_name") or "Unknown source"
        for source in sources
    }

    valid_source_ids = set(source_map)
    all_supported = True

    for sentence_number, sentence in enumerate(sentences, start=1):
        sentence = sentence.strip()

        if (
            not sentence
            or sentence.startswith("#")
            or _is_citation_only(sentence)
            or _is_heading_only(sentence)
        ):
            continue

        citation_groups = _application_citation_groups(
            sentence,
            valid_source_ids,
        )

        if not citation_groups:
            all_supported = False

            if feedback is not None:
                feedback.append(
                    f"Sentence {sentence_number}: {sentence}\n"
                    "VERDICT: UNSUPPORTED\n"
                    "REASON: No valid application citation was found."
                )

            continue

        cited_ids = {
            source_id
            for group in citation_groups
            for source_id in group
        }

        distinct_cited_files = {
            source_file_map[source_id]
            for source_id in cited_ids
        }

        mismatched_ids = _mismatched_filename_citations(sentence, sources, cited_ids)
        if mismatched_ids:
            all_supported = False
            if feedback is not None:
                bad_desc = ", ".join(
                    f"[{cid}] ({source_file_map[cid]})" for cid in mismatched_ids
                )
                feedback.append(
                    f"Sentence {sentence_number}: {sentence}\n"
                    "VERDICT: UNSUPPORTED\n"
                    f"REASON: Citation(s) {bad_desc} do not match the file name(s) stated in this sentence."
                )
            continue

        # Exact source wording can be checked locally ONLY when every citation
        # belongs to the same file; multi-file citations must be checked so one
        # file's claim cannot falsely cite unrelated files too.
        claim = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", sentence)
        claim = re.sub(r"^\s*(?:[-*+•]\s+|\d+\.\s+)", "", claim).strip()
        claim = re.sub(r"\s+([.,;:!?])", r"\1", claim)
        normalize = lambda value: " ".join(value.casefold().split())
        if (
            len(distinct_cited_files) == 1
            and claim
            and any(normalize(claim) in normalize(source_map[i]) for i in cited_ids)
        ):
            continue

        cited_sources = [src for src in sources if src["citation_id"] in cited_ids]
        ungrounded_nouns = _ungrounded_proper_nouns(sentence, cited_sources, question=question)
        if ungrounded_nouns:
            all_supported = False
            if feedback is not None:
                feedback.append(
                    f"Sentence {sentence_number}: {sentence}\n"
                    "VERDICT: UNSUPPORTED\n"
                    f"REASON: Proper noun(s) {', '.join(repr(n) for n in ungrounded_nouns)} "
                    "do not appear in the cited source text. Copy exact names and abbreviations "
                    "as written in the source without expanding acronyms."
                )
            continue

        cited_evidence = "\n\n".join(
            f"Source [{source_id}] ({source_file_map[source_id]}):\n{source_map[source_id]}"
            for source_id in sorted(cited_ids)
        )

        multi_file_rule = (
            "When multiple different files are cited together, mark UNSUPPORTED if a claim describes "
            "ONLY one file's system or features while citing unrelated files too.\n"
            if len(distinct_cited_files) > 1
            else ""
        )

        verification_prompt = f"""Check whether the cited text supports every factual claim in the answer sentence.
Mark SUPPORTED for faithful paraphrases, summaries, grammatical rewording, or combining details stated in the cited text.
Mark UNSUPPORTED if the sentence adds facts not present in the cited text, contradicts it, invents an acronym expansion, replaces an abbreviation with a guessed full name, mixes up terms or definitions, or attributes details from a different document to the cited source.
{multi_file_rule}Mark UNCERTAIN if the cited text is ambiguous.

First write one short sentence comparing the answer sentence to the cited text, then on the final line write exactly one of:
VERDICT: SUPPORTED
VERDICT: UNSUPPORTED
VERDICT: UNCERTAIN

Answer sentence: {sentence}
Cited text: {cited_evidence}
"""


        try:
            raw_verdict = _call_ollama(
                prompt=verification_prompt,
                model=model,
                base_url=ollama_url,
                num_predict=100,
            ).strip().upper()

            print(
                f"SEMANTIC VERIFIER SENTENCE {sentence_number}:",
                repr(raw_verdict),
            )

            verdict = _parse_verifier_verdict(
                raw_verdict, ("SUPPORTED", "UNSUPPORTED", "UNCERTAIN")
            ) or "UNCERTAIN"
            if verdict == "SUPPORTED" and re.search(
                r"\b(whereas the cited text|does not mention|doesn't mention|"
                r"does not support|doesn't support|"
                r"not mentioned in the cited|not present in the cited|"
                r"not stated in the cited|not supported by|incorrectly states|"
                r"contradicts the cited|cannot be verified from|no mention of)\b",
                raw_verdict,
                re.I,
            ):
                verdict = "UNSUPPORTED"
            elif verdict == "UNSUPPORTED":
                misread = _verifier_misread_quote(raw_verdict, cited_evidence)
                if misread:
                    recheck_prompt = (
                        verification_prompt
                        + f'\nNote: The cited text DOES contain the exact phrase "{misread}". '
                        "Re-read the cited text carefully and re-evaluate."
                    )
                    raw_verdict = _call_ollama(
                        prompt=recheck_prompt,
                        model=model,
                        base_url=ollama_url,
                        num_predict=100,
                    ).strip().upper()
                    print(
                        f"SEMANTIC VERIFIER RECHECK SENTENCE {sentence_number}:",
                        repr(raw_verdict),
                    )
                    verdict = _parse_verifier_verdict(
                        raw_verdict, ("SUPPORTED", "UNSUPPORTED", "UNCERTAIN")
                    ) or "UNCERTAIN"

        except RuntimeError as exc:
            if feedback is not None:
                feedback.append(
                    f"Sentence {sentence_number}: {sentence}\n"
                    f"VERIFICATION ERROR: {exc}"
                )

            raise RuntimeError(f"Evidence verification failed: {exc}") from exc

        if verdict != "SUPPORTED":
            all_supported = False

            if feedback is not None:
                feedback.append(
                    f"Sentence {sentence_number}: {sentence}\n"
                    f"VERDICT: {verdict}\n"
                    f"VERIFIER RESPONSE: {raw_verdict}"
                )

    return all_supported



def _sanitize_excerpt_citations(text: str, max_source_id: int) -> str:
    """Neutralize paper bibliography brackets (e.g. [9], [3]-[5]) in prompt excerpts."""
    def _replace(match: re.Match[str]) -> str:
        inner = match.group(1)
        nums = [int(n) for n in re.findall(r"\d+", inner)]
        if any(n > max_source_id for n in nums):
            return f"(ref {inner})"
        return match.group(0)

    return re.sub(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]", _replace, text)


_NUMBER_WORDS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def _requested_document_numbers(question: str) -> list[int]:
    """Extract explicit numbered document references like 'paper 2' or 'doc 6'."""
    nums: list[int] = []
    for m in re.finditer(
        r"\b(?:paper|document|doc|file|report|study)s?\s*#?\s*(\d{1,2})\b",
        question,
        re.I,
    ):
        n = int(m.group(1))
        if n not in nums:
            nums.append(n)
    # Also handle ranges/pairs like "papers 1 and 5" or "papers 2, 4, and 6".
    for grp in re.finditer(
        r"\b(?:papers?|documents?|docs?|files?)\s+(\d{1,2}(?:(?:\s*,\s*(?:and|&)?\s*|\s+(?:and|&)\s+)\d{1,2})+)\b",
        question,
        re.I,
    ):
        for nm in re.findall(r"\d{1,2}", grp.group(1)):
            n = int(nm)
            if n not in nums:
                nums.append(n)
    return nums


def _requested_filenames(question: str) -> list[str]:
    """Extract explicit file names (e.g., foo.pdf, report.docx) named in the question."""
    found: list[str] = []
    for m in re.finditer(r"\b([A-Za-z0-9._-]+\.(?:pdf|docx?|txt|html?|md))\b", question, re.I):
        fn = m.group(1)
        if fn.casefold() not in {x.casefold() for x in found}:
            found.append(fn)
    return found


def _match_filename_to_number(file_name: str, number: int) -> bool:
    """Return True if a file name ends with or clearly identifies the given document number."""
    stem = re.sub(r"\.[^.]+$", "", file_name.strip().casefold())
    return bool(re.search(rf"(?:^|[^0-9]){number}(?:$|[^0-9])", stem))


def _missing_explicit_document_references(
    question: str,
    answer: str,
    sources: list[dict],
    valid_source_ids: set[int],
) -> list[str]:
    """Return explicitly requested document labels absent from the answer's cited sources."""
    req_nums = _requested_document_numbers(question)
    req_files = _requested_filenames(question)
    if not req_nums and not req_files:
        return []

    files_by_id = {
        src["citation_id"]: (src.get("file_name") or "").strip()
        for src in sources
        if (src.get("file_name") or "").strip()
    }
    cited_ids = {
        sid
        for grp in _application_citation_groups(answer, valid_source_ids)
        for sid in grp
    }
    cited_files = {files_by_id[i] for i in cited_ids if i in files_by_id}
    missing: list[str] = []

    for n in req_nums:
        if not any(_match_filename_to_number(fn, n) for fn in cited_files):
            missing.append(f"document {n}")
    for rf in req_files:
        if not any(rf.casefold() in fn.casefold() for fn in cited_files):
            missing.append(rf)
    return missing


def _requested_list_count(question: str) -> int | None:
    """Return explicit requested item count N when a question asks for N items (2..10)."""
    # Match patterns like "which five datasets", "what are the three paradigms",
    # "list 4 methods", "name two formulations", avoiding hyphenated modifiers like "two-stage".
    m = re.search(
        r"\b(?:which|what\s+are\s+(?:the\s+)?|list\s+(?:the\s+)?|name\s+(?:the\s+)?|give\s+(?:the\s+)?|identify\s+(?:the\s+)?|tell(?:\s+me)?\s+(?:the\s+)?)"
        r"\s*(two|three|four|five|six|seven|eight|nine|ten|[2-9]|10)(?!-)\s+[a-z][a-z0-9\- ]{1,35}\b",
        question,
        re.I,
    )
    if not m:
        return None
    raw = m.group(1).casefold()
    if raw in _NUMBER_WORDS:
        return _NUMBER_WORDS[raw]
    if raw.isdigit():
        n = int(raw)
        return n if 2 <= n <= 10 else None
    return None


def _count_enumerated_items(answer: str) -> int:
    """Count distinct enumerated items in an answer (bullets, numbered items, or inline list)."""
    bullet_lines = [
        line.strip()
        for line in answer.splitlines()
        if re.match(r"^(?:[-*+•]|\d+[.)])\s+\S+", line.strip())
    ]
    if bullet_lines:
        return len(bullet_lines)

    # Check concise inline list after ':' or 'are'/'include'.
    cleaned = re.sub(r"\[[\d,\s]+\]", "", answer).strip()
    m = re.search(r"(?::|\bare\b|\binclude\b|\bincludes\b)\s+([^.?!\n]{3,280})", cleaned, re.I)
    if m:
        parts = [
            p.strip(" ,;:()")
            for p in re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(1))
            if p.strip(" ,;:()")
        ]
        if len(parts) >= 2:
            return len(parts)
    # Fallback: count distinct capitalized/comma-separated phrases across sentences
    return 1 if cleaned else 0


def _missing_list_count(question: str, answer: str) -> tuple[int, int] | None:
    """Return (requested, found) when an explicit N-item question has fewer than N items."""
    req = _requested_list_count(question)
    if req is None:
        return None
    found = _count_enumerated_items(answer)
    if found < req:
        return (req, found)
    return None


def _missing_comparison_documents(
    question: str,
    answer: str,
    sources: list[dict],
    valid_source_ids: set[int],
) -> list[str]:
    """Return file names omitted from an explicit document-level comparison answer."""
    from src.retrieval.evidence_selection import evidence_intent, is_document_level_query

    explicit_missing = _missing_explicit_document_references(question, answer, sources, valid_source_ids)
    if explicit_missing:
        return explicit_missing

    if evidence_intent(question) != "comparison" or not is_document_level_query(question):
        return []
    files_by_id = {
        source["citation_id"]: (source.get("file_name") or "").strip()
        for source in sources
        if (source.get("file_name") or "").strip()
    }
    distinct_files = set(files_by_id.values())
    if len(distinct_files) < 2:
        return []
    cited_ids = {
        source_id
        for group in _application_citation_groups(answer, valid_source_ids)
        for source_id in group
    }
    cited_files = {files_by_id[i] for i in cited_ids if i in files_by_id}
    return sorted(distinct_files - cited_files)


def _clean_excerpt_sentences(text: str, max_source_id: int) -> list[str]:
    """Extract clean, complete, non-figure sentences from a document excerpt."""
    import unicodedata

    raw = unicodedata.normalize("NFKC", str(text or ""))
    raw = re.sub(r"([A-Za-z])-\s+([a-z])", r"\1\2", raw)
    cleaned = _sanitize_excerpt_citations(" ".join(raw.split()), max_source_id)
    raw_sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+|(?<=[.!?])(?=[A-Z])", cleaned)
        if 6 <= len(part.split()) <= 90
    ]
    if not raw_sentences and cleaned:
        raw_sentences = [
            part.strip()
            for part in re.split(r"(?<=[.!?])\s+|(?<=[.!?])(?=[A-Z])", cleaned)
            if 3 <= len(part.split()) <= 120
        ] or [cleaned]
    complete = []
    for sent in raw_sentences:
        # Skip truncated chunk-boundary fragments starting with lowercase/punctuation.
        if not re.match(r"^[A-Z\"“(]", sent):
            continue
        # Skip figure/chart axis dumps (e.g. "1st 5th 10th ... Accuracy 20 Total...")
        # and web/HTML UI chrome scraped from print-to-PDF pages.
        if (
            re.search(r"\bFigure\s+\d+\s*:", sent)
            or re.search(r"\b\d+(?:st|nd|rd|th)\s+\d+(?:st|nd|rd|th)\b", sent)
            or re.search(r"\|\||<\s*Share\b|\(\./[a-z0-9_./-]+\)|\bmen\s+avatar\b", sent, re.I)
        ):
            continue
        tokens = sent.split()
        numeric_tokens = sum(1 for tok in tokens if re.search(r"\d", tok))
        if tokens and numeric_tokens / len(tokens) > 0.3:
            continue
        complete.append(sent)
    focused = [
        part for part in complete
        if re.search(
            r"\b(we introduce|we propose|we present|we explore|we evaluate|our model|our method|"
            r"the proposed|this project|framework|model|methodolog|method|retriev|evaluat|"
            r"metric|dataset|architecture|dual-encoder|seq2seq|chunking|pipeline|system)\b",
            part,
            re.I,
        )
    ]
    return focused or complete or raw_sentences[:2]


def _comparison_excerpts(question: str, sources: list[dict], model: str) -> dict | None:
    """Build exact per-document comparison excerpts when synthesis misses a file."""
    from src.retrieval.evidence_selection import evidence_intent

    if evidence_intent(question) != "comparison":
        return None
    by_file: dict[str, list[dict]] = {}
    for source in sources:
        fname = (source.get("file_name") or "").strip()
        if fname:
            by_file.setdefault(fname, []).append(source)
    if len(by_file) < 2:
        return None

    sections_out = []
    used = []
    max_source_id = len(sources)
    for fname, file_sources in by_file.items():
        bullets = []
        for source in file_sources[:2]:
            citation = source["citation_id"]
            chosen = _clean_excerpt_sentences(source.get("text") or "", max_source_id)[:2]
            if chosen:
                bullets.extend(f"- {sent} [{citation}]" for sent in chosen)
                used.append(source)
        if bullets:
            sections_out.append(f"**{fname}:**\n" + "\n".join(bullets))
    if not sections_out:
        return None
    return {
        "question": question,
        "answer": "\n\n".join(sections_out),
        "sources": used,
        "model": model,
        "grounded": True,
        "answer_verified": True,
        "answer_method": "source_excerpt",
        "verification_status": "source_excerpt",
        "unanswered_parts": [],
    }


def _generate_multi_doc_comparison(
    question: str,
    sources: list[dict],
    model: str,
    verifier_model: str,
    ollama_url: str,
) -> dict:
    """Generate and verify a concise grounded summary per document for 3+ doc comparisons."""
    by_file: dict[str, list[dict]] = {}
    for source in sources:
        fname = (source.get("file_name") or "").strip() or "Unknown source"
        by_file.setdefault(fname, []).append(source)

    # When the user explicitly requests specific document numbers or filenames
    # (e.g., "Compare paper 2 and paper 6"), restrict summarization to those
    # matching files so unrelated retrieved papers are never substituted.
    req_nums = _requested_document_numbers(question)
    req_files = _requested_filenames(question)
    if req_nums or req_files:
        matched_by_file = {
            fname: fsrcs
            for fname, fsrcs in by_file.items()
            if any(_match_filename_to_number(fname, n) for n in req_nums)
            or any(rf.casefold() in fname.casefold() for rf in req_files)
        }
        if matched_by_file:
            by_file = matched_by_file

    max_source_id = len(sources)
    sections_out: list[str] = []
    used_sources_by_id: dict[int, dict] = {}
    fallback_files: list[str] = []
    skipped_files: list[str] = []

    for fname, file_sources in by_file.items():
        doc_ids = {src["citation_id"] for src in file_sources}
        excerpts_text = "\n\n".join(
            f"[{src['citation_id']}] {fname} (pages {src['page_numbers']}; "
            f"sections {', '.join(src['sections'])})\n"
            f"{_sanitize_excerpt_citations(src['text'], max_source_id)}"
            for src in file_sources
        )
        example_id = file_sources[0]["citation_id"]
        doc_prompt = (
            f"You are checking and summarizing ONLY {fname} to answer this question:\n"
            f"{question}\n\n"
            "Rules:\n"
            "1. FIRST check relevance: if this document is unrelated to the question (for example, it is a personal profile/resume/admin page rather than a research paper or technical document addressing the question), reply with EXACTLY: NOT_RELEVANT\n"
            "2. Otherwise, write 1-2 concise bullet points stating what this document actually states relevant to the question, based ONLY on the excerpt(s) below.\n"
            f"3. End EVERY bullet point with the matching citation number in square brackets (e.g., [{example_id}]).\n"
            "4. Do NOT invent facts, do NOT expand acronyms unless written in the excerpt, do NOT claim a document 'proposes a system' unless the excerpt explicitly says so, and do NOT write headings or extra notes.\n\n"
            f"Excerpts for {fname}:\n{excerpts_text}\n\nResponse:"
        )
        doc_bullets = ""
        doc_verified = False
        doc_irrelevant = False
        try:
            draft = _clean_generated_answer(
                _call_ollama(
                    prompt=doc_prompt,
                    model=model,
                    base_url=ollama_url,
                    num_predict=180,
                ),
                question,
            )
            if draft and re.match(r"^\s*[-*•]?\s*NOT[_\s-]?RELEVANT\b", draft, re.I):
                doc_irrelevant = True
                draft = ""
            if draft and _is_explicit_abstention(draft):
                draft = ""
            if draft:
                draft = _remove_duplicate_sentences(draft)
                # Keep only cited factual bullet lines belonging to this document.
                lines = [
                    line.strip() for line in draft.splitlines()
                    if line.strip() and not _is_heading_only(line) and _application_citation_groups(line, doc_ids)
                ]
                if lines:
                    candidate = "\n".join(
                        line if re.match(r"^(?:[-*+•]|\d+\.)\s+", line) else f"- {line}"
                        for line in lines
                    )
                    feedback: list[str] = []
                    if _verify_citation_support(
                        candidate, file_sources, model=verifier_model, ollama_url=ollama_url, feedback=feedback, question=question
                    ):
                        doc_bullets = candidate
                        doc_verified = True
                    else:
                        filtered = _remove_rejected_sentences(candidate, feedback)
                        if filtered and _validate_citations(filtered, doc_ids):
                            doc_bullets = filtered
                            doc_verified = True
                        else:
                            repair_prompt = (
                                "Rewrite 1-2 short, strictly faithful bullets using ONLY the exact facts in the excerpt(s) below. "
                                f"End every bullet with [{example_id}]. Return only the bullets.\n\n"
                                f"Excerpts for {fname}:\n{excerpts_text}\n\n"
                                f"Feedback:\n" + "\n".join(feedback)
                            )
                            revised = _clean_generated_answer(
                                _call_ollama(
                                    prompt=repair_prompt,
                                    model=model,
                                    base_url=ollama_url,
                                    num_predict=180,
                                ),
                                question,
                            )
                            rev_lines = [
                                line.strip() for line in revised.splitlines()
                                if line.strip() and not _is_heading_only(line) and _application_citation_groups(line, doc_ids)
                            ]
                            if rev_lines:
                                rev_cand = "\n".join(
                                    line if re.match(r"^(?:[-*+•]|\d+\.)\s+", line) else f"- {line}"
                                    for line in rev_lines
                                )
                                rev_fb: list[str] = []
                                if _verify_citation_support(
                                    rev_cand, file_sources, model=verifier_model, ollama_url=ollama_url, feedback=rev_fb, question=question
                                ):
                                    doc_bullets = rev_cand
                                    doc_verified = True
                                else:
                                    rev_filtered = _remove_rejected_sentences(rev_cand, rev_fb)
                                    if rev_filtered and _validate_citations(rev_filtered, doc_ids):
                                        doc_bullets = rev_filtered
                                        doc_verified = True
        except RuntimeError:
            doc_bullets = ""

        if doc_irrelevant:
            skipped_files.append(fname)
            continue

        if not doc_verified or not doc_bullets:
            fallback_files.append(fname)
            fallback_lines = []
            for src in file_sources[:1]:
                chosen = _clean_excerpt_sentences(src.get("text") or "", max_source_id)[:2]
                fallback_lines.extend(f"- {sent} [{src['citation_id']}]" for sent in chosen)
            doc_bullets = "\n".join(fallback_lines)

        if doc_bullets:
            cited_here = {
                cid
                for grp in _application_citation_groups(doc_bullets, doc_ids)
                for cid in grp
            }
            for src in file_sources:
                if src["citation_id"] in cited_here:
                    used_sources_by_id[src["citation_id"]] = src
            sections_out.append(f"**{fname}:**\n{doc_bullets}")

    if not sections_out:
        return {
            "question": question,
            "answer": INSUFFICIENT_EVIDENCE,
            "sources": [],
            "retrieved_sources": sources,
            "model": model,
            "grounded": False,
            "answer_verified": False,
            "verification_status": "unverified",
        }

    used_sources = [used_sources_by_id[i] for i in sorted(used_sources_by_id)]
    answer_text = "\n\n".join(sections_out)

    # For cross-document synthesis questions (common problems/techniques,
    # similarities/differences, conflicts, research gaps, stronger evidence),
    # add a short grounded summary citing ONLY the already-verified per-document facts.
    wants_synthesis = bool(
        re.search(
            r"\b(common|similarities|differences|differ|different|conflict\w*|disagree\w*|"
            r"contradict\w*|inconsistent|more effective|strongest|"
            r"which\s+(?:research\s+)?paper|research\s+gaps?|across)\b",
            question,
            re.I,
        )
    )
    if wants_synthesis and len(sections_out) >= 2:
        id_map_text = ", ".join(
            f"[{src['citation_id']}] = {src.get('file_name') or 'Unknown source'}"
            for src in used_sources
        )
        synth_prompt = (
            f"Question: {question}\n\n"
            f"Source citation mapping: {id_map_text}\n\n"
            "Using ONLY the verified per-document summaries below, write 2-3 concise bullet points "
            "directly answering the cross-document question (common themes, key differences, conflicting claims/numbers if any, or which "
            "paper provides stronger evidence based ONLY on the metrics/facts stated below).\n"
            "Rules:\n"
            "1. Each bullet MUST compare or connect at least 2 different papers from the summaries below (naming each exact file name).\n"
            "2. End EVERY bullet with the EXACT matching citation number(s) from the mapping above (e.g., [1], [2]).\n"
            "3. NEVER cite a paper's number unless that paper is explicitly named and supported in the bullet.\n"
            "4. Do NOT add any facts not present in the summaries below.\n"
            "5. If two documents state conflicting numbers or conclusions on the same point, explicitly note the disagreement and cite both.\n"
            "6. Return only the bullet points.\n\n"
            f"Verified summaries:\n{answer_text}\n\nSummary bullets:"
        )
        try:
            synth = _clean_generated_answer(
                _call_ollama(
                    prompt=synth_prompt,
                    model=model,
                    base_url=ollama_url,
                    num_predict=220,
                ),
                question,
            )
            synth_lines = [
                line.strip()
                for line in synth.splitlines()
                if line.strip() and not _is_heading_only(line)
                and _application_citation_groups(line, set(used_sources_by_id))
            ]
            if synth_lines:
                synth_cand = "\n".join(
                    line if re.match(r"^(?:[-*+•]|\d+\.)\s+", line) else f"- {line}"
                    for line in synth_lines
                )
                synth_fb: list[str] = []
                if _verify_citation_support(
                    synth_cand, used_sources, model=verifier_model, ollama_url=ollama_url,
                    feedback=synth_fb, question=question,
                ):
                    answer_text = f"**Cross-document summary:**\n{synth_cand}\n\n{answer_text}"
                else:
                    kept = _remove_rejected_sentences(synth_cand, synth_fb)
                    if kept and _validate_citations(kept, set(used_sources_by_id)):
                        answer_text = f"**Cross-document summary:**\n{kept}\n\n{answer_text}"
        except RuntimeError:
            pass

    missing_explicit = _missing_explicit_document_references(
        question, answer_text, used_sources, set(used_sources_by_id)
    )
    if missing_explicit:
        note = (
            f"Note: Supporting evidence for {', '.join(missing_explicit)} was not found "
            "in the retrieved passages, so a complete comparison cannot be made."
        )
        result = {
            "question": question,
            "answer": f"{answer_text}\n\n{note}",
            "sources": used_sources,
            "model": model,
            "grounded": bool(used_sources),
            "answer_verified": False,
            "verification_status": "partial",
            "generation_status": "partial_comparison",
            "missing_subjects": missing_explicit,
            "unanswered_parts": missing_explicit,
        }
        if skipped_files:
            result["skipped_files"] = skipped_files
        return result

    if not fallback_files:
        result = {
            "question": question,
            "answer": answer_text,
            "sources": used_sources,
            "model": model,
            "grounded": True,
            "answer_verified": True,
            "verification_status": "verified",
        }
        if skipped_files:
            result["skipped_files"] = skipped_files
        return result
    result = {
        "question": question,
        "answer": answer_text,
        "sources": used_sources,
        "model": model,
        "grounded": True,
        "answer_verified": True,
        "answer_method": "source_excerpt",
        "verification_status": "source_excerpt",
        "generation_status": "partial_verification",
        "fallback_files": fallback_files,
    }
    if skipped_files:
        result["skipped_files"] = skipped_files
    return result


def _build_prompt(
    question: str,
    chunks: list[dict],
    information_requirements: list[str] | None = None,
) -> str:
    """Build a clear, structured, document-grounded prompt with citation examples."""
    evidence = []
    max_source_id = len(chunks)
    for index, chunk in enumerate(chunks, 1):
        source = _build_source(chunk, index)
        clean_text = _sanitize_excerpt_citations(source["text"], max_source_id)
        evidence.append(
            f"[{index}] {source['file_name']} (pages {source['page_numbers']}; "
            f"sections {', '.join(source['sections'])})\n"
            f"{clean_text}"
        )
    requirements_block = ""
    if information_requirements:
        items = "\n".join(f"- {item}" for item in information_requirements)
        requirements_block = f"\nCover these details when supported by the excerpts:\n{items}\n"

    from src.retrieval.evidence_selection import evidence_intent, is_document_level_query, question_facets
    facets = question_facets(question)
    distinct_files = {
        (chunk.get("file_name") or "").strip()
        for chunk in chunks
        if (chunk.get("file_name") or "").strip()
    }
    extra_rules = []
    if len(facets) > 1:
        extra_rules.append(
            "This question has multiple parts—answer EVERY part explicitly using the matching excerpts."
        )
    if len(distinct_files) > 1:
        ids_by_file: dict[str, list[str]] = {}
        for index, chunk in enumerate(chunks, 1):
            fname = (chunk.get("file_name") or "").strip()
            if fname:
                ids_by_file.setdefault(fname, []).append(f"[{index}]")
        file_list = ", ".join(
            f"{fname} ({', '.join(cids)})"
            for fname, cids in sorted(ids_by_file.items())
        )
        if evidence_intent(question) == "comparison" and is_document_level_query(question):
            extra_rules.append(
                f"You MUST cover EVERY compared document separately: {file_list}. "
                "For each document, briefly state its purpose/goal, model/architecture, "
                "methodology/approach, and tools/datasets/metrics ONLY when stated in its excerpts. "
                "Put each document's facts in separate bullets citing only that document's excerpt number (e.g., [1]). "
                "End with 1-2 bullets comparing their key differences naming each document explicitly and citing both excerpt numbers. "
                "Use the exact file names above; NEVER turn excerpt numbers like [3] or [4] into paper numbers. "
                "NEVER attribute features from one document to another, and NEVER write vague labels like 'the other project'."
            )
        else:
            extra_rules.append(
                f"Explicitly name each document's file name ({file_list}) when attributing a paper-specific claim, "
                "and NEVER attribute features or terms from one document to a different document. "
                "Prefer putting each item or concept in its own bullet citing the single best matching excerpt."
            )
    extra_rules_text = "".join(
        f"{idx}. {rule}\n" for idx, rule in enumerate(extra_rules, start=8)
    )

    return (
        "You are a precise document Q&A assistant. Answer the question using ONLY the excerpts below.\n"
        "Rules:\n"
        "1. Write a clear, natural, well-structured answer in your own words (staying strictly faithful to the excerpts).\n"
        "2. Do NOT use any outside knowledge, do NOT mix up definitions, do NOT invent acronym expansions, and do NOT replace abbreviations or short names with guessed full names — copy names and abbreviations exactly as written in the excerpts.\n"
        "3. Do NOT add robotic labels like 'From the document:' or repeat section titles as bare headings.\n"
        f"4. Put ONLY the matching excerpt number ([1] to [{max_source_id}]) in square brackets at the end of EVERY factual sentence or bullet item (e.g., [1] or [2]). Never invent or copy other reference numbers.\n"
        "5. If the question asks for multiple items or parts, use concise bullet points so each part is clearly answered.\n"
        "6. Keep existing approaches, proposed methods, and future work strictly separate. "
        "Distinguish proposed/planned designs and evaluation criteria from completed experiments: "
        "if a document only describes a plan without completed numerical results or a final model selection, state that explicitly.\n"
        "7. If the excerpts do not contain the answer, say exactly: "
        f"\"{INSUFFICIENT_EVIDENCE}\"\n"
        f"{extra_rules_text}"
        f"{requirements_block}\n"
        f"Question: {question}\n\n"
        "Excerpts:\n" + "\n\n".join(evidence) + "\n\nAnswer:"
    )

_GENERIC_SUBJECT_WORDS = {
    "a", "an", "the", "this", "that", "these", "those", "it", "its", "they",
    "them", "their", "he", "she", "his", "her", "we", "our", "you", "your",
    "i", "me", "my", "who", "what", "when", "where", "why", "how", "which",
    "is", "are", "was", "were", "be", "been", "being", "do", "does", "did",
    "has", "have", "had", "can", "could", "will", "would", "should", "may",
    "might", "and", "or", "but", "not", "no", "in", "on", "at", "of", "to",
    "for", "from", "with", "by", "as", "into", "about", "over", "under",
    "between", "among", "across", "than", "then", "also", "more", "most",
    "give", "tell", "show", "explain", "describe", "define", "list", "name",
    "summarize", "summary", "outline", "identify", "compare", "comparison",
    "difference", "differences", "differ", "different", "similarities",
    "similarity", "similar", "distinguish", "versus", "vs", "same", "common",
    "both", "all", "each", "every", "any", "some", "many", "much", "other",
    "another", "such", "only", "just", "very", "here", "there", "please",
    "project", "projects", "paper", "papers", "document", "documents", "doc",
    "docs", "file", "files", "study", "studies", "report", "reports",
    "article", "articles", "work", "works", "research", "system", "systems",
    "model", "models", "method", "methods", "methodology", "methodologies",
    "approach", "approaches", "framework", "frameworks", "architecture",
    "architectures", "technique", "techniques", "technology", "technologies",
    "tool", "tools", "dataset", "datasets", "benchmark", "benchmarks",
    "metric", "metrics", "result", "results", "finding", "findings",
    "outcome", "outcomes", "conclusion", "conclusions", "limitation",
    "limitations", "gap", "gaps", "problem", "problems", "issue", "issues",
    "challenge", "challenges", "objective", "objectives", "aim", "aims",
    "goal", "goals", "purpose", "purposes", "contribution", "contributions",
    "overview", "introduction", "abstract", "future", "scope", "enhancement",
    "enhancements", "improvement", "improvements", "proposed", "existing",
    "traditional", "conventional", "prior", "previous", "current", "new",
    "main", "major", "key", "best", "better", "strongest", "effective",
    "selected", "uploaded", "given", "available", "provided", "mentioned",
    "used", "use", "using", "invented", "created", "built", "developed",
    "founded", "released", "made", "designed", "evaluated", "trained",
    "tested", "studied", "discussed", "covered", "addressed", "solved",
    "solve", "step", "steps", "way", "ways", "reason", "reasons", "meaning",
    "info", "information", "detail", "details", "evidence", "performance",
    "accuracy", "quality", "skills", "skill", "education", "college",
    "school", "university", "profile", "author", "authors", "student",
    "person", "individual", "user", "users", "module", "modules",
    "component", "components", "pipeline", "pipelines", "process",
    "procedure", "workflow", "evaluation", "analysis", "experiment",
    "experiments", "experimental", "setup", "plan", "data", "text",
    "answer", "answers", "question", "questions", "context", "query",
    "queries", "retrieval", "generation", "augmentation", "chunking",
    "chunk", "chunks", "embedding", "embeddings", "reranking", "rerank",
    "hybrid", "dense", "sparse", "lexical", "semantic", "dynamic",
    "conflict", "conflicts", "conflicting", "disagree", "disagreement",
    "contradict", "contradiction", "inconsistent", "multiple", "several",
    "ai", "ml", "nlp", "api", "pdf", "docx", "html", "txt",
    "contain", "contains", "contained", "according", "actually", "working",
    "good", "bad", "thing", "say", "says", "said", "mention", "mentions",
    "mentioned", "launched", "achieve", "achieved", "prove", "proven",
    "always", "completely", "exact", "percentage", "completed", "yet",
    "today", "relevant", "simple", "words", "recommend", "recommends",
    "better", "worse", "superior", "outperform", "outperforms", "equal",
    "identical", "main", "part", "point", "idea", "anything", "something",
    "nothing", "everything", "anyone", "someone", "everyone", "someone",
    "around", "across", "within", "without", "through", "during", "after",
    "before", "under", "still", "even", "now", "well", "does", "done",
    "paper1", "paper2", "paper3", "paper4", "paper5", "paper6",
    "first", "second", "third", "fourth", "fifth", "sixth",
}

_SELF_DOC_REFERENCE_RE = re.compile(
    r"\b(?:this|the|our|my|uploaded|selected|given|provided|attached)\s+"
    r"(?:project|paper|document|doc|file|study|report|system|model|framework|work|proposal|research|one|method|approach)\b"
    r"|\bfrom\s+this\b|\bdiffer\s+from\s+this\b|\bdifferent\s+from\s+this\b"
    r"|\bthis\b(?:\s+one)?[.?!]*$|\bit\b",
    re.I,
)


def _has_self_reference(question: str) -> bool:
    """Return True when the question points to the uploaded document/project itself."""
    return bool(_SELF_DOC_REFERENCE_RE.search(question))


def _extract_question_subjects(question: str) -> list[str]:
    """Extract explicit named or topical subjects targeted by a user question."""
    cleaned = question.strip()
    if not cleaned:
        return []

    found: list[str] = []
    seen: set[str] = set()

    def _add(raw_token: str) -> None:
        tok = raw_token.strip(".,;:?!\"'()[]{}")
        if not tok:
            return
        low = tok.casefold()
        if len(low) < 2 or low in _GENERIC_SUBJECT_WORDS:
            return
        # Ignore bare integers or year tokens unless attached to a name (e.g. GPT-4).
        if re.fullmatch(r"\d+", low):
            return
        if low in seen:
            return
        seen.add(low)
        found.append(tok)

    # 1. Mixed-case/camelCase/hyphenated/versioned tokens anywhere (e.g., ChatGPT, GraphRAG, GPT-4, SELF-RAG).
    for match in re.finditer(r"\b[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+\b|\b[A-Za-z]+[A-Z][A-Za-z0-9]*\b", cleaned):
        _add(match.group(0))

    # 2. Explicit target phrases (even in all lowercase or comma/conjunction lists,
    # e.g. "give about chatgpt", "according to chatgpt,google", "contain chatgpt information",
    # "google ai and our project are same", "who invented the internet", "capital of japan").
    phrase_patterns = [
        r"\b(?:give|tell\s+me|explain|describe|define|info(?:rmation)?)\s+(?:about|on|regarding)\s+([a-z0-9][a-z0-9._+-]*(?:[\s,/]+(?:or|and)?[\s,/]*[a-z0-9][a-z0-9._+-]*){0,3})",
        r"\baccording\s+to\s+([a-z0-9][a-z0-9._+-]*(?:[\s,/]+(?:or|and)?[\s,/]*[a-z0-9][a-z0-9._+-]*){0,3})",
        r"\b(?:contains?|includes?|mentions?|mentioned|covers?)\s+(?:any\s+|about\s+)?([a-z0-9][a-z0-9._+-]*(?:[\s,/]+(?:or|and)?[\s,/]*[a-z0-9][a-z0-9._+-]*){0,3})\s*(?:information|info|details?|data|references?)?",
        r"\bsay(?:s|ing)?\s+about\s+([a-z0-9][a-z0-9._+-]*(?:[\s,/]+(?:or|and)?[\s,/]*[a-z0-9][a-z0-9._+-]*){0,3})",
        r"\b(?:when|where|who|how)\s+(?:was|were|is|are|did|does|do)\s+([a-z0-9][a-z0-9._+-]*(?:\s+[a-z0-9][a-z0-9._+-]*)?)",
        r"\b(?:invented|created|founded|launched|released|built|won)\s+(?:the\s+|a\s+|an\s+)?([a-z0-9][a-z0-9._+-]*(?:\s+[a-z0-9][a-z0-9._+-]*){0,2})",
        r"\b(?:capital|population|weather|ceo|founder|president|area|height|distance|size|price|cost)\s+(?:of|in|at|today)\s*(?:the\s+)?([a-z0-9][a-z0-9._+-]*)",
        r"\b(?:how\s+many)\s+([a-z0-9][a-z0-9._+-]*)\s+(?:are|is|were|was)\b",
        r"\b(?:is|are)\s+([a-z0-9][a-z0-9._+-]*)\s+(?:differ(?:ent|s)?|similar|better|worse|the\s+same|mentioned|included|used|discussed)\b",
        r"\b(?:same\s+as|better\s+than|worse\s+than|differ(?:ent|s)?\s+from|compare\s+(?:with|to|between)|distinguish\s+(?:from|between))\s+(?:the\s+|a\s+|an\s+)?([a-z0-9][a-z0-9._+-]*(?:\s+[a-z0-9][a-z0-9._+-]*)?)",
        r"\b([a-z0-9][a-z0-9._+-]*)\s+(?:and|or)\s+(?:our|this|the)\s+(?:project|paper|system|model|document)\s+(?:is|are)\s+(?:the\s+)?same\b",
        r"^\s*([a-z0-9][a-z0-9._+-]*)(?:\s+ai)?\s+(?:and|or)\s+(?:our|this|the)\s+(?:project|paper|system|model|document)\b",
        r"\b([a-z0-9][a-z0-9._+-]*)\s+(?:vs\.?|versus)\s+([a-z0-9][a-z0-9._+-]*)\b",
        r"\bbetween\s+([a-z0-9][a-z0-9._+-]*)\s+and\s+([a-z0-9][a-z0-9._+-]*)\b",
        r"\b(?:what\s+(?:is|are|was|were)|about)\s+(?:the\s+|a\s+|an\s+)?([a-z0-9][a-z0-9._+-]*(?:\s+[a-z0-9][a-z0-9._+-]*)?)",
    ]
    for pat in phrase_patterns:
        for match in re.finditer(pat, cleaned, re.I):
            for group in match.groups():
                if not group:
                    continue
                for piece in re.split(r"[\s,/]+", group):
                    _add(piece)

    # 3. Mid-sentence capitalized proper nouns / acronyms (skip index 0).
    for match in re.finditer(r"(?<![A-Za-z0-9])[A-Z][A-Za-z0-9]{1,}\b", cleaned):
        if match.start() == 0:
            continue
        before = cleaned[:match.start()].rstrip()
        if not before or before[-1] in ".!?":
            continue
        _add(match.group(0))

    # Drop redundant parts already covered by a hyphenated entity (e.g. keep "Self-RAG" without duplicate "Self", "RAG").
    hyphenated_parts = {
        part.casefold()
        for tok in found
        if "-" in tok
        for part in tok.split("-")
        if len(part) >= 2
    }
    if hyphenated_parts:
        found = [
            tok for tok in found
            if "-" in tok or tok.casefold() not in hyphenated_parts
        ]
    return found


def _subject_in_sources(subject: str, sources: list[dict]) -> bool:
    """Check whether a subject token appears in any retrieved source chunk or metadata."""
    target = subject.casefold()
    compact_target = re.sub(r"[^a-z0-9]+", "", target)
    for src in sources:
        haystack = " ".join([
            str(src.get("text") or ""),
            str(src.get("file_name") or ""),
            str(src.get("section_heading") or ""),
            " ".join(str(s) for s in (src.get("sections") or [])),
        ]).casefold()
        if re.search(rf"(?<![a-z0-9]){re.escape(target)}(?![a-z0-9])", haystack):
            return True
        if len(compact_target) >= 4:
            # Handle hyphen/space variations like "self-rag" vs "selfrag".
            compact_haystack = re.sub(r"[^a-z0-9]+", "", haystack)
            if compact_target in compact_haystack:
                return True
    return False


def _missing_question_subjects(question: str, sources: list[dict]) -> list[str]:
    """Return explicit named/topical subjects from the question absent from all sources."""
    subjects = _extract_question_subjects(question)
    if not subjects:
        return []
    return [subj for subj in subjects if not _subject_in_sources(subj, sources)]


def _generate_partial_comparison(
    question: str,
    sources: list[dict],
    missing_subjects: list[str],
    model: str,
    verifier_model: str,
    ollama_url: str,
) -> dict:
    """Answer only the documented side of a comparison and state what is missing."""
    missing_list = ", ".join(missing_subjects)
    max_source_id = len(sources)
    ids = {src["citation_id"] for src in sources}
    evidence = "\n\n".join(
        f"[{src['citation_id']}] {src.get('file_name') or 'Unknown source'} "
        f"(pages {src.get('page_numbers')}; sections {', '.join(src.get('sections') or [])})\n"
        f"{_sanitize_excerpt_citations(src['text'], max_source_id)}"
        for src in sources
    )
    partial_prompt = (
        f"The user asked: {question}\n\n"
        f"The excerpts below do NOT contain information about: {missing_list}.\n"
        "Rules:\n"
        "1. Summarize ONLY what the excerpts state about the documented project/system/approach (in 2-4 concise bullet points).\n"
        f"2. Put ONLY the matching excerpt number ([1] to [{max_source_id}]) in square brackets at the end of EVERY bullet.\n"
        f"3. Do NOT mention {missing_list} in the bullets and do NOT guess or invent comparisons.\n"
        "4. Do NOT use outside knowledge.\n"
        "5. Return only the bullet points.\n\n"
        f"Excerpts:\n{evidence}\n\nBullets:"
    )
    supported_body = ""
    try:
        draft = _clean_generated_answer(
            _call_ollama(
                prompt=partial_prompt,
                model=model,
                base_url=ollama_url,
                num_predict=260,
            ),
            question,
        )
        if draft and not _is_explicit_abstention(draft):
            draft = _remove_duplicate_sentences(draft)
            lines = [
                line.strip()
                for line in draft.splitlines()
                if line.strip()
                and not _is_heading_only(line)
                and _application_citation_groups(line, ids)
                and not any(
                    re.search(rf"(?<![a-z0-9]){re.escape(ms.casefold())}(?![a-z0-9])", line.casefold())
                    for ms in missing_subjects
                )
            ]
            if lines:
                candidate = "\n".join(
                    line if re.match(r"^(?:[-*+•]|\d+\.)\s+", line) else f"- {line}"
                    for line in lines
                )
                feedback: list[str] = []
                if _verify_citation_support(
                    candidate, sources, model=verifier_model, ollama_url=ollama_url,
                    feedback=feedback, question=question,
                ):
                    supported_body = candidate
                else:
                    filtered = _remove_rejected_sentences(candidate, feedback)
                    if filtered and _validate_citations(filtered, ids):
                        supported_body = filtered
    except RuntimeError:
        supported_body = ""

    if not supported_body:
        # Use direct clean sentences from the documented source(s) as the supported portion.
        fallback_lines = []
        used_fallback_ids: set[int] = set()
        for src in sources[:2]:
            chosen = _clean_excerpt_sentences(src.get("text") or "", max_source_id)[:2]
            for sent in chosen:
                fallback_lines.append(f"- {sent} [{src['citation_id']}]")
                used_fallback_ids.add(src["citation_id"])
        supported_body = "\n".join(fallback_lines)

    note = (
        f"Note: The uploaded document(s) do not contain evidence about {missing_list}, "
        "so a complete comparison cannot be made."
    )
    answer = f"{supported_body}\n\n{note}" if supported_body else note
    cited = {i for grp in _application_citation_groups(supported_body, ids) for i in grp}
    return {
        "question": question,
        "answer": answer,
        "sources": [src for src in sources if src["citation_id"] in cited],
        "model": model,
        "grounded": bool(cited),
        "answer_verified": False,
        "verification_status": "partial",
        "generation_status": "partial_comparison",
        "missing_subjects": missing_subjects,
        "unanswered_parts": missing_subjects,
    }


def _verify_question_coverage(
    question: str, answer: str, model: str, ollama_url: str,
) -> bool:
    """Check that a cited answer actually addresses the question and every requested part."""
    from src.retrieval.evidence_selection import evidence_intent, question_facets
    facets = question_facets(question)
    intents = {evidence_intent(part) for part in facets}
    extra_rules = []
    if "existing" in intents:
        extra_rules.append("A discussion of a proposed solution does not explain the existing problem.")
    if "future" in intents:
        extra_rules.append("Future work must be addressed separately when requested.")
    if "comparison" in intents:
        extra_rules.append(
            "For a comparison, the answer must cover EACH compared subject/document with grounded evidence; "
            "if one compared subject is missing or unsupported, reply INCOMPLETE."
        )
    rules_text = (" " + " ".join(extra_rules)) if extra_rules else ""

    if len(facets) < 2:
        prompt = (
            "Check whether the answer directly and relevantly addresses the user's question "
            "(including the specific subject, metric, concept, document, or entity requested). "
            "It does NOT need to include every extra detail from the document; mark COMPLETE if it "
            "correctly answers what was asked about the exact right subject. "
            "Mark INCOMPLETE if: (a) it talks about a different subject or document, "
            "(b) it defines or explains a neighboring concept/metric instead of the one asked, "
            "(c) it substitutes a generic role/component name instead of the specific requested model/entity, "
            "(d) it substitutes a generic document summary for an unanswered question, or "
            "(e) it omits the requested fact or gives fewer items than an explicit count asked for. "
            f"{rules_text}\n\n"
            "First write one short sentence explaining why, then on the final line write exactly one of:\n"
            "VERDICT: COMPLETE\n"
            "VERDICT: INCOMPLETE\n\n"
            f"Question: {question}\n\nAnswer:\n{answer}"
        )
    else:
        parts = "\n".join(f"{i}. {part}" for i, part in enumerate(facets, 1))
        prompt = (
            "Check whether the answer addresses every requested part of the question "
            "(it does NOT need to include every extra detail or metric from the source). "
            f"{rules_text}\n\n"
            "First write one short sentence explaining why, then on the final line write exactly one of:\n"
            "VERDICT: COMPLETE\n"
            "VERDICT: INCOMPLETE\n\n"
            f"Full question: {question}\nRequested parts:\n{parts}\n\nAnswer:\n{answer}"
        )
    verdict = _call_ollama(
        prompt=prompt,
        model=model, base_url=ollama_url, num_predict=80,
    ).strip().upper()
    print(f"COVERAGE VERIFIER: {verdict!r}")
    return _parse_verifier_verdict(verdict, ("COMPLETE", "INCOMPLETE")) == "COMPLETE"


def _is_explicit_abstention(answer: str) -> bool:
    """Recognize answers that explicitly decline to answer the question."""

    if not isinstance(answer, str) or not answer.strip():
        return False

    abstention_patterns = [
        r"^\s*i\s+(?:could not|couldn't|cannot|can't)\s+"
        r"(?:find|identify|retrieve|locate)\s+"
        r"enough\s+(?:relevant\s+)?evidence\b",

        r"^\s*(?:there is|there's)\s+"
        r"(?:not enough|insufficient)\s+evidence\s+"
        r"to answer\b",

        r"^\s*(?:the )?retrieved evidence\s+"
        r"(?:is|was)\s+insufficient\s+"
        r"to answer\b",

        r"^\s*i\s+(?:cannot|can't|could not|couldn't)\s+"
        r"answer\s+(?:this question|the question)\b",
    ]

    return any(
        re.search(pattern, answer.strip(), re.IGNORECASE)
        for pattern in abstention_patterns
    )


def _aim_excerpt(question: str, chunks: list[dict], model: str) -> dict | None:
    """Find an explicit purpose statement, preferring the abstract."""
    from src.retrieval.evidence_selection import question_facets
    if len(question_facets(question)) > 1:
        return None
    if not re.search(r"\b(aim|objective|purpose|goal)\b", question, re.I):
        return None
    import unicodedata
    candidates = []
    for chunk in chunks:
        heading = str(chunk.get("section_heading") or "").lower()
        if not re.search(r"abstract|introduction|objectives?", heading):
            continue
        raw = unicodedata.normalize("NFKC", str(chunk.get("text") or ""))
        raw = re.sub(r"(\w)-[ \t]*\r?\n[ \t]*(\w)", r"\1\2", raw)
        text = " ".join(raw.split())
        sentences = re.split(r"(?<=[.!?])\s+|(?<=[.!?])(?=[A-Z])", text)
        for position, sentence in enumerate(sentences):
            explicit = re.search(
                r"\bwe (?:explore|propose|present|investigate|aim|introduce|develop|show|address|focus|build)\b|"
                r"\b(?:our|this (?:paper|study|project)(?:'s)?) (?:aim|objective|goal|purpose)\b|"
                r"\b(?:this|the|our|proposed) (?:project|study|paper|work|system)\b.{0,220}?"
                r"\b(?:focuses on|aims to|seeks to|investigates|addresses|is designed to)\b|"
                r"\b(?:the|our) (?:aim|goal|purpose) of (?:this|our|the proposed)\b",
                sentence, re.I)
            if explicit and 8 <= len(sentence.split()) <= 100:
                score = (3 if "abstract" in heading else 0) - min(position, 20) * 0.02
                candidates.append((score, sentence, chunk, text))
    if not candidates:
        return None
    _, sentence, chunk, text = max(candidates, key=lambda item: item[0])
    source = _build_source({**chunk, "text": text}, 1)
    return {"question": question, "answer": f"{sentence} [1]",
            "sources": [source], "model": model, "grounded": True,
            "answer_verified": True, "answer_method": "source_excerpt",
            "verification_status": "source_excerpt"}


def _section_excerpts(question: str, sources: list[dict], model: str) -> dict | None:
    """Return attributed passages for each requested aspect when synthesis fails."""
    import unicodedata
    from src.retrieval.evidence_selection import (
        evidence_intent, question_facets, SECTION_PREFERENCES,
    )
    labels = {
        "future": "Future work",
        "existing": "Existing approaches and limitations",
        "results": "Results",
        "evaluation_plan": "Evaluation plan",
        "datasets": "Datasets and benchmarks",
        "methods": "Methods and proposed approach",
        "overview": "Document overview",
    }
    question_subjects = _extract_question_subjects(question)
    eligible_sources = (
        [src for src in sources if any(_subject_in_sources(subj, [src]) for subj in question_subjects)]
        if question_subjects
        else sources
    )
    if question_subjects and not eligible_sources:
        return None
    quotes, used, seen, missing = [], [], set(), []
    for facet in question_facets(question):
        intent = evidence_intent(facet)
        if intent not in labels:
            missing.append(facet)
            continue
        headings = SECTION_PREFERENCES[intent]
        if intent == "overview" and re.search(r"\bobjectives?\b", facet, re.I):
            headings = ("objectives", "abstract", "introduction", "conclusion")
        ranked = []
        for source in eligible_sources:
            if source.get("citation_id") in seen:
                continue
            heading = str(source.get("section_heading") or "").lower()
            preference = next((len(headings)-i for i, h in enumerate(headings) if h in heading), 0)
            if not preference:
                continue
            if intent == "future" and "future" not in heading:
                continue
            if intent != "future" and heading.startswith("future"):
                continue
            ranked.append((preference, source))
        # Prefer dedicated Future Scope sections over Conclusion+Future hybrids.
        if intent == "future" and ranked:
            dedicated = [
                (pref + (4 if str(src.get("section_heading") or "").strip().lower() in (
                    "future scope", "future work", "future enhancements", "future improvements", "future"
                ) else -2 if "conclusion" in str(src.get("section_heading") or "").lower() else 0), src)
                for pref, src in ranked
            ]
            ranked = dedicated
        if not ranked:
            missing.append(facet)
            continue
        source = max(ranked, key=lambda item: item[0])[1]
        citation = source["citation_id"]
        if citation in seen:
            continue
        raw = unicodedata.normalize("NFKC", str(source.get("text") or ""))
        raw = re.sub(r"([A-Za-z])-\s+([a-z])", r"\1\2", raw)
        text = " ".join(raw.split())
        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+|(?<=[.!?])(?=[A-Z])", text)
                     if 5 <= len(part.split()) <= 100]
        if intent == "overview" and re.search(r"\bobjectives?\b", facet, re.I):
            items = re.findall(r"(?:^|\s)\d+\.\s*(.*?)(?=\s+\d+\.\s*|$)", text)
            sentences = [item.strip() for item in items if item.strip()] or sentences[:3]
        elif intent == "overview":
            matches = [part for part in sentences if re.search(
                r"\b(this|our|the proposed) (project|study|paper|system|work)\b|\bwe (propose|present|explore)\b",
                part, re.I)]
            sentences = (matches or sentences)[:2]
        elif intent == "methods":
            matches = [part for part in sentences if re.search(
                r"embedding|BM25|chunk|rerank|retriev|context|model|algorithm|architecture", part, re.I)]
            if re.search(r"rerank", facet, re.I):
                matches = [part for part in sentences if re.search(r"rerank", part, re.I)]
            sentences = (matches or sentences)[:3]
        elif intent == "evaluation_plan":
            matches = [part for part in sentences if re.search(
                r"evaluat|compar|test|quality|latency|cost|metric|measure|verify", part, re.I)]
            sentences = (matches or sentences)[:3]
        elif intent == "existing":
            matches = [part for part in sentences if re.search(
                r"conventional|existing|traditional|fixed.size|limitations?|fail|single chunk|reviewed work", part, re.I)]
            sentences = (matches or sentences)[:3]
        elif intent == "future":
            sentences = sentences[:8]
        else:
            sentences = sentences[:2]
        if not sentences:
            missing.append(facet)
            continue
        quotes.append("\n".join(f"- {part} [{citation}]" for part in sentences))
        used.append(source)
        seen.add(citation)
    if not quotes:
        return None
    return {"question": question, "answer": "\n\n".join(quotes), "sources": used,
            "model": model, "grounded": True, "answer_verified": True,
            "answer_method": "source_excerpt", "verification_status": "source_excerpt",
            "unanswered_parts": missing}


def _field_excerpt(question: str, sources: list[dict], model: str) -> dict | None:
    """Return exact matching label/field lines when synthesis fails on unlabeled chunks."""
    stop = {
        "what", "are", "is", "the", "a", "an", "of", "in", "on", "for", "to",
        "his", "her", "their", "its", "my", "our", "this", "that", "these",
        "those", "who", "where", "when", "why", "how", "does", "do", "did",
        "can", "tell", "give", "show", "list", "me", "please", "from", "about",
    }
    raw_terms = re.findall(r"[a-z0-9]+", question.casefold())
    terms = {t for t in raw_terms if t not in stop and len(t) >= 3}
    if not terms:
        return None
    # Expand common question synonyms so paraphrases like "where he studies"
    # match lines containing degree/institution terms (e.g. "btech", "college").
    synonym_groups = [
        (
            {"study", "studies", "studying", "studied", "college", "school", "university", "institute", "education"},
            {"study", "studies", "studying", "college", "school", "university", "institute", "btech", "mtech", "bsc", "msc", "phd", "degree", "pursuing", "pursuring", "academic"},
        ),
        (
            {"phone", "mobile", "number", "contact", "call"},
            {"phone", "mobile", "contact", "tel", "telephone"},
        ),
        (
            {"work", "works", "job", "role", "position", "company", "employer"},
            {"work", "job", "role", "position", "company", "employer", "intern", "engineer", "developer"},
        ),
    ]
    expanded_terms = set(terms)
    for triggers, extras in synonym_groups:
        if terms & triggers:
            expanded_terms |= extras
    terms = expanded_terms

    hits: list[tuple[float, str, dict]] = []
    for source in sources:
        citation = source["citation_id"]
        lines = [line.strip() for line in str(source.get("text") or "").splitlines() if line.strip()]
        for idx, line in enumerate(lines):
            low = line.casefold()
            line_words = set(re.findall(r"[a-z0-9]+", low))
            # Standalone label line (e.g., "Skills") followed by value line(s).
            if len(line.split()) <= 4 and (terms & line_words) and ":" not in line:
                values = []
                for nxt in lines[idx + 1 : idx + 3]:
                    if re.match(r"^(?:copyright|view uploaded|edit\s*\(|share\b)", nxt, re.I):
                        break
                    if len(nxt.split()) <= 30:
                        values.append(nxt)
                if values:
                    snippet = f"{line}: {'; '.join(values)}"
                    hits.append((3.0 + len(terms & line_words), snippet, source))
                    continue
            # Inline "Label : Value" match.
            if ":" in line:
                label_part = line.split(":", 1)[0].casefold()
                label_words = set(re.findall(r"[a-z0-9]+", label_part))
                overlap = len(terms & label_words)
                if overlap:
                    hits.append((2.5 + overlap, line, source))
                    continue
            # General keyword overlap on content line.
            overlap = len(terms & line_words)
            if overlap and len(line.split()) >= 4:
                hits.append((float(overlap), line, source))

    if not hits:
        return None
    hits.sort(key=lambda item: -item[0])
    chosen_lines = []
    used = []
    seen_ids = set()
    seen_text = set()
    for _, snippet, source in hits:
        key = snippet.casefold()
        if key in seen_text:
            continue
        seen_text.add(key)
        chosen_lines.append(f"- {snippet} [{source['citation_id']}]")
        if source["citation_id"] not in seen_ids:
            seen_ids.add(source["citation_id"])
            used.append(source)
        if len(chosen_lines) >= 2:
            break
    return {
        "question": question,
        "answer": "\n".join(chosen_lines),
        "sources": used,
        "model": model,
        "grounded": True,
        "answer_verified": True,
        "answer_method": "source_excerpt",
        "verification_status": "source_excerpt",
        "unanswered_parts": [],
    }


def generate_answer(
    question: str,
    top_k: int = 5,
    candidate_k: int = 30,
    use_cross_encoder: bool = True,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    index_path: str = DEFAULT_INDEX_PATH,
    metadata_path: str = DEFAULT_METADATA_PATH,
    retrieved_chunks: list[dict] | None = None,
    expand_context: bool = True,
    context_neighbors: int = 1,
    context_same_section_only: bool = True,
    context_similarity_threshold: float = 0.35,
    raise_on_evidence_selection_error: bool = False,
    information_requirements: list[str] | None = None,
    verifier_model: str = DEFAULT_VERIFIER_MODEL,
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
        raise ValueError(
            "candidate_k must be greater than or equal to top_k."
        )

    if not isinstance(use_cross_encoder, bool):
        raise ValueError("use_cross_encoder must be a boolean.")

    if information_requirements is not None:
        if (
            not isinstance(information_requirements, list)
            or any(
                not isinstance(item, str) or not item.strip()
                for item in information_requirements
            )
        ):
            raise ValueError(
                "information_requirements must be a list of non-empty strings."
            )

    # Step 1: Use supplied collection results or retrieve from an index.
    if retrieved_chunks is not None:
        if not isinstance(retrieved_chunks, list):
            raise ValueError("retrieved_chunks must be a list.")

        if any(not isinstance(chunk, dict) for chunk in retrieved_chunks):
            raise ValueError(
                "Every retrieved chunk must be a dictionary."
            )

        chunks = [dict(chunk) for chunk in retrieved_chunks]

    else:
        chunks = retrieve(
            question,
            index_path=index_path,
            metadata_path=metadata_path,
            candidate_k=candidate_k,
            final_k=top_k,
            expand_context=expand_context,
            context_neighbors=context_neighbors,
            context_same_section_only=context_same_section_only,
            context_similarity_threshold=context_similarity_threshold,
            hybrid_search=True,
            use_cross_encoder=use_cross_encoder,
        )

    # Step 2: Check whether evidence was retrieved.
    if not chunks:
        return {
            "question": question,
            "answer": INSUFFICIENT_EVIDENCE,
            "sources": [],
            "model": model,
            "grounded": False,
            "answer_verified": False,
        }

    original_chunks = list(chunks)

    # Retrieval supplies ranked passages. Generation and verification share
    # exactly the same numbered source records.
    chunks = [c for c in chunks[:top_k] if str(c.get("text") or c.get("context_text") or "").strip()]
    if not chunks:
        return {"question": question, "answer": INSUFFICIENT_EVIDENCE,
                "sources": [], "model": model, "grounded": False,
                "answer_verified": False, "verification_status": "no_evidence"}
    sources = [_build_source(chunk, i) for i, chunk in enumerate(chunks, 1)]
    from src.retrieval.evidence_selection import evidence_intent, is_document_level_query
    distinct_files = {
        (src.get("file_name") or "").strip()
        for src in sources
        if (src.get("file_name") or "").strip()
    }
    # Check whether named/topical subjects requested by the user actually exist
    # in the retrieved evidence BEFORE multi-document routing or generation, so
    # comparing a documented file against an undocumented entity never bypasses
    # partial-evidence handling.
    missing_subjects = _missing_question_subjects(question, sources)
    if missing_subjects:
        subjects = _extract_question_subjects(question)
        has_documented_subject = (
            _has_self_reference(question)
            or any(subj not in missing_subjects for subj in subjects)
        )
        if evidence_intent(question) == "comparison" and has_documented_subject:
            return _generate_partial_comparison(
                question=question,
                sources=sources,
                missing_subjects=missing_subjects,
                model=model,
                verifier_model=verifier_model,
                ollama_url=ollama_url,
            )
        return {
            "question": question,
            "answer": INSUFFICIENT_EVIDENCE,
            "sources": [],
            "retrieved_sources": sources,
            "model": model,
            "grounded": False,
            "answer_verified": False,
            "verification_status": "abstained",
            "missing_subjects": missing_subjects,
        }

    if len(distinct_files) >= 3 and is_document_level_query(question):
        return _generate_multi_doc_comparison(
            question=question,
            sources=sources,
            model=model,
            verifier_model=verifier_model,
            ollama_url=ollama_url,
        )

    prompt = _build_prompt(question, chunks, information_requirements)
    try:
        answer = _clean_generated_answer(
            _call_ollama(prompt=prompt, model=model, base_url=ollama_url), question)
    except RuntimeError:
        excerpt = _aim_excerpt(question, chunks, model) or _section_excerpts(question, sources, model)
        if excerpt:
            excerpt["generation_status"] = "model_unavailable"
            return excerpt
        raise

    if len(_split_answer_sentences(answer)) > 1:
        answer = _remove_duplicate_sentences(answer)

    ids = {source["citation_id"] for source in sources}

    if _is_explicit_abstention(answer):
        return {
            "question": question,
            "answer": INSUFFICIENT_EVIDENCE,
            "sources": [],
            "retrieved_sources": sources,
            "model": model,
            "grounded": False,
            "answer_verified": False,
            "verification_status": "abstained",
        }

    if not _validate_citations(answer, ids):
        # First drop any uncited generic lead-in if every remaining factual line is cited.
        lines = [line.strip() for line in answer.splitlines() if line.strip()]
        cited_only = "\n".join(
            line for line in lines
            if _is_heading_only(line)
            or line.startswith("#")
            or _application_citation_groups(line, ids)
        ).strip()
        if (
            cited_only
            and any(_application_citation_groups(line, ids) for line in cited_only.splitlines())
            and _validate_citations(cited_only, ids)
            and len(cited_only.splitlines()) >= max(2, len(lines) - 2)
        ):
            answer = cited_only

    if not _validate_citations(answer, ids):
        example_id = min(ids)
        repair = (
            "Add the exact excerpt citation number in square brackets (such as "
            f"[{example_id}]) at the end of EVERY factual sentence and bullet item. "
            "Do not remove accurate facts from the draft. Do not add new facts. "
            "If the excerpts cannot answer the question, return: "
            f"\"{INSUFFICIENT_EVIDENCE}\"\n"
            "Return only the cited answer.\n\n"
            + prompt + "\n\nDraft answer to cite:\n" + answer
        )
        try:
            answer = _clean_generated_answer(
                _call_ollama(prompt=repair, model=model, base_url=ollama_url), question)
            if len(_split_answer_sentences(answer)) > 1:
                answer = _remove_duplicate_sentences(answer)
        except RuntimeError:
            excerpt = _aim_excerpt(question, chunks, model) or _section_excerpts(question, sources, model)
            if excerpt:
                excerpt["generation_status"] = "repair_unavailable"
                return excerpt
            raise

        if _is_explicit_abstention(answer):
            return {
                "question": question,
                "answer": INSUFFICIENT_EVIDENCE,
                "sources": [],
                "retrieved_sources": sources,
                "model": model,
                "grounded": False,
                "answer_verified": False,
                "verification_status": "abstained",
            }

        if not _validate_citations(answer, ids):
            lines = [line.strip() for line in answer.splitlines() if line.strip()]
            cited_only = "\n".join(
                line for line in lines
                if _is_heading_only(line)
                or line.startswith("#")
                or _application_citation_groups(line, ids)
            ).strip()
            if (
                cited_only
                and any(_application_citation_groups(line, ids) for line in cited_only.splitlines())
                and _validate_citations(cited_only, ids)
            ):
                answer = cited_only

    verified = False
    claims_verified = False
    coverage_verified = False
    list_shortfall: tuple[int, int] | None = None
    missing_docs_final: list[str] = []
    if not _is_explicit_abstention(answer) and _validate_citations(answer, ids):
        feedback = []
        try:
            claims_verified = _verify_citation_support(
                answer, sources, model=verifier_model, ollama_url=ollama_url, feedback=feedback, question=question)
            verified = claims_verified
            missing_docs = _missing_comparison_documents(question, answer, sources, ids)
            if verified and missing_docs:
                verified = False
                missing_docs_final = missing_docs
                ids_by_file: dict[str, list[str]] = {}
                for src in sources:
                    fname = (src.get("file_name") or "").strip()
                    if fname:
                        ids_by_file.setdefault(fname, []).append(f"[{src['citation_id']}]")
                expected_text = ", ".join(
                    f"{fname} ({', '.join(cids)})" for fname, cids in sorted(ids_by_file.items())
                )
                feedback.append(
                    f"Missing comparison document(s): {', '.join(missing_docs)}. "
                    f"You MUST include grounded evidence and citations for EVERY requested document: {expected_text}."
                )
            if verified:
                list_shortfall = _missing_list_count(question, answer)
                if list_shortfall:
                    verified = False
                    req_n, found_n = list_shortfall
                    feedback.append(
                        f"The question asks for {req_n} distinct items, but the draft lists only {found_n}. "
                        f"Include all {req_n} supported items from the excerpts, or explicitly state if fewer are present."
                    )
            if verified:
                coverage_verified = _verify_question_coverage(question, answer, verifier_model, ollama_url)
                if not coverage_verified:
                    verified = False
                    feedback.append(
                        "The answer does not directly address the user's question or omits a requested part/subject. "
                        f"If the excerpts do not contain evidence for what was asked, reply exactly: \"{INSUFFICIENT_EVIDENCE}\""
                    )
        except RuntimeError:
            excerpt = (
                _comparison_excerpts(question, sources, model)
                or _aim_excerpt(question, chunks, model)
                or _section_excerpts(question, sources, model)
            )
            if excerpt:
                excerpt["generation_status"] = "verification_unavailable"
                return excerpt
            raise
        if not verified:
            filtered_first = _remove_rejected_sentences(answer, feedback)
            orig_sents = [
                s for s in _split_answer_sentences(answer)
                if s.strip() and not s.strip().startswith("#")
                and not _is_citation_only(s) and not _is_heading_only(s)
            ]
            kept_sents = [
                s for s in _split_answer_sentences(filtered_first)
                if s.strip() and not s.strip().startswith("#")
                and not _is_citation_only(s) and not _is_heading_only(s)
            ] if filtered_first else []
            if (
                filtered_first
                and len(kept_sents) >= max(2, (len(orig_sents) + 1) // 2)
                and _validate_citations(filtered_first, ids)
                and not _missing_comparison_documents(question, filtered_first, sources, ids)
                and _missing_list_count(question, filtered_first) is None
                and _verify_question_coverage(question, filtered_first, verifier_model, ollama_url)
            ):
                answer, verified, coverage_verified = filtered_first, True, True
                list_shortfall = None
                missing_docs_final = []

        if not verified:
            # Give the model one chance to correct unsupported claims while
            # retaining every compared document and requested question part.
            repair = (
                "Rewrite the answer to the question using only the excerpts. "
                "Correct or remove unsupported claims. Answer each part and "
                "cover EVERY compared document separately when comparing files. "
                "Put [1], [2], etc. after each factual sentence using the matching "
                f"excerpt number. If the excerpts do not answer the question, reply exactly: \"{INSUFFICIENT_EVIDENCE}\"\n"
                "Return only the answer.\n\n"
                + prompt + "\nDraft:\n" + answer + "\nVerification feedback:\n"
                + "\n".join(feedback)
            )
            revised = ""
            revised_feedback: list[str] = []
            try:
                revised = _clean_generated_answer(
                    _call_ollama(prompt=repair, model=model, base_url=ollama_url), question)
                if len(_split_answer_sentences(revised)) > 1:
                    revised = _remove_duplicate_sentences(revised)
                if _is_explicit_abstention(revised):
                    if (
                        evidence_intent(question) == "comparison"
                        and is_document_level_query(question)
                        and len(distinct_files) >= 2
                        and not _missing_question_subjects(question, sources)
                    ):
                        break_to_excerpt = True
                    else:
                        return {
                            "question": question,
                            "answer": INSUFFICIENT_EVIDENCE,
                            "sources": [],
                            "retrieved_sources": sources,
                            "model": model,
                            "grounded": False,
                            "answer_verified": False,
                            "verification_status": "abstained",
                        }
                else:
                    break_to_excerpt = False
                if not break_to_excerpt and _validate_citations(revised, ids) and _verify_citation_support(
                    revised, sources, model=verifier_model, ollama_url=ollama_url, feedback=revised_feedback, question=question
                ):
                    rev_missing = _missing_comparison_documents(question, revised, sources, ids)
                    rev_shortfall = _missing_list_count(question, revised)
                    if not rev_missing and rev_shortfall is None:
                        revised_coverage_ok = _verify_question_coverage(
                            question, revised, verifier_model, ollama_url
                        )
                        if revised_coverage_ok:
                            answer, verified, coverage_verified = revised, True, True
                            list_shortfall = None
                            missing_docs_final = []
                    else:
                        missing_docs_final = rev_missing or missing_docs_final
                        list_shortfall = rev_shortfall or list_shortfall
            except RuntimeError:
                pass
            if (
                not verified
                and claims_verified
                and coverage_verified
                and not _missing_comparison_documents(question, answer, sources, ids)
                and _missing_list_count(question, answer) is None
            ):
                # Retain the first draft only when claims, coverage, explicit documents,
                # comparison documents, AND list-count completeness checks ALL passed.
                verified = True
            if not verified:
                files_by_id = {
                    src["citation_id"]: (src.get("file_name") or "").strip()
                    for src in sources
                }
                candidates = []
                filtered_revised = ""
                if revised and revised_feedback:
                    filtered_revised = _remove_rejected_sentences(revised, revised_feedback)
                    if filtered_revised:
                        candidates.append(filtered_revised)
                if filtered_first:
                    candidates.append(filtered_first)
                # For comparisons, merge verified sentences from both passes if needed
                # so verified facts for every selected document are retained.
                if filtered_revised and filtered_first and _missing_comparison_documents(
                    question, filtered_revised, sources, ids
                ):
                    merged_lines = []
                    seen_lines = set()
                    for cand in (filtered_revised, filtered_first):
                        for line in cand.splitlines():
                            norm_line = " ".join(line.casefold().split())
                            if norm_line and norm_line not in seen_lines:
                                seen_lines.add(norm_line)
                                merged_lines.append(line)
                    merged_cand = "\n".join(merged_lines).strip()
                    if merged_cand:
                        candidates.append(merged_cand)
                valid_filtered = [
                    cand for cand in candidates
                    if cand and _validate_citations(cand, ids)
                    and any(_application_citation_groups(s, ids) for s in _split_answer_sentences(cand))
                ]
                if valid_filtered:
                    # Rank by distinct documents covered first, then citation IDs, then richness.
                    best = max(
                        valid_filtered,
                        key=lambda c: (
                            len({
                                files_by_id.get(i, "")
                                for g in _application_citation_groups(c, ids)
                                for i in g
                                if files_by_id.get(i, "")
                            }),
                            len({i for g in _application_citation_groups(c, ids) for i in g}),
                            len(_split_answer_sentences(c)),
                        ),
                    )
                    if (
                        not _missing_comparison_documents(question, best, sources, ids)
                        and _missing_list_count(question, best) is None
                    ):
                        try:
                            if _verify_question_coverage(question, best, verifier_model, ollama_url):
                                answer = best
                                verified = True
                                coverage_verified = True
                                list_shortfall = None
                                missing_docs_final = []
                        except RuntimeError:
                            pass
                    elif claims_verified and not (
                        evidence_intent(question) == "comparison"
                        and is_document_level_query(question)
                        and len(distinct_files) >= 2
                        and not _missing_question_subjects(question, sources)
                    ):
                        # Preserve partial supported facts honestly without stamping Verified.
                        partial_cited = {i for grp in _application_citation_groups(best, ids) for i in grp}
                        notes = []
                        best_missing = _missing_comparison_documents(question, best, sources, ids)
                        if best_missing:
                            notes.append(f"missing supporting evidence for: {', '.join(best_missing)}")
                        best_short = _missing_list_count(question, best)
                        if best_short:
                            notes.append(f"only {best_short[1]} of {best_short[0]} requested items were verified in the retrieved passages")
                        note_text = f"\n\nNote: This answer is partial ({'; '.join(notes)})." if notes else ""
                        return {
                            "question": question,
                            "answer": f"{best}{note_text}",
                            "sources": [src for src in sources if src["citation_id"] in partial_cited],
                            "model": model,
                            "grounded": bool(partial_cited),
                            "answer_verified": False,
                            "verification_status": "partial",
                            "generation_status": "partial_verification",
                            "missing_subjects": best_missing,
                            "unanswered_parts": notes,
                        }
        # Clean up chatty repair preambles and any orphan heading/colon lead-in lines
        # whose body was removed during verification filtering.
        if verified:
            raw_lines = [line for line in answer.splitlines()]
            while raw_lines and (
                not raw_lines[0].strip()
                or re.match(
                    r"^\s*(?:here(?:'s| is)\s+(?:the\s+)?(?:revised|corrected|updated|final)\s+answer\b.*:|(?:revised|corrected|updated|final)\s+answer\s*:)",
                    raw_lines[0],
                    re.I,
                )
            ):
                raw_lines.pop(0)
            cleaned_lines = []
            for idx, line in enumerate(raw_lines):
                if _is_heading_only(line):
                    # Look ahead past blank lines; drop if EOF, followed by another heading,
                    # or a bulleted empty label right above another bulleted "Label: value".
                    next_nonempty = next(
                        (later for later in raw_lines[idx + 1:] if later.strip()),
                        None,
                    )
                    if (
                        next_nonempty is None
                        or _is_heading_only(next_nonempty)
                        or (
                            re.match(r"^\s*[-*+•]\s+", line)
                            and re.match(r"^\s*[-*+•]\s+[A-Z][^.!?:]{0,40}:\s+\S", next_nonempty)
                        )
                    ):
                        continue
                cleaned_lines.append(line)
            while cleaned_lines and not cleaned_lines[-1].strip():
                cleaned_lines.pop()
            answer = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines)).strip()

    if not verified:
        # For document-level comparisons where ALL files are present in `sources`,
        # prefer complete per-document excerpts before falling back to partial.
        if (
            evidence_intent(question) == "comparison"
            and is_document_level_query(question)
            and len(distinct_files) >= 2
            and not _missing_question_subjects(question, sources)
        ):
            excerpt = _comparison_excerpts(question, sources, model)
            if excerpt:
                excerpt["generation_status"] = "verification_failed"
                return excerpt
        # Preserve factually verified partial answers when the only shortfall is
        # missing explicit documents or fewer items than explicitly requested.
        if (
            claims_verified
            and (missing_docs_final or list_shortfall)
            and _validate_citations(answer, ids)
        ):
            partial_cited = {i for grp in _application_citation_groups(answer, ids) for i in grp}
            notes = []
            if missing_docs_final:
                notes.append(f"missing supporting evidence for: {', '.join(missing_docs_final)}")
            if list_shortfall:
                notes.append(
                    f"only {list_shortfall[1]} of {list_shortfall[0]} requested items were supported in the retrieved passages"
                )
            note_text = f"\n\nNote: This answer is partial ({'; '.join(notes)})."
            return {
                "question": question,
                "answer": f"{answer}{note_text}",
                "sources": [source for source in sources if source["citation_id"] in partial_cited],
                "model": model,
                "grounded": bool(partial_cited),
                "answer_verified": False,
                "verification_status": "partial",
                "generation_status": "partial_verification",
                "missing_subjects": missing_docs_final,
                "unanswered_parts": notes,
            }
        # When verification failed specifically because the draft did not address
        # the question (coverage/relevance check failed) and no uploaded comparison
        # document was simply omitted from synthesis, never dump an unrelated
        # document summary — abstain with Insufficient Evidence.
        if (
            claims_verified
            and not coverage_verified
            and not _missing_comparison_documents(question, answer, sources, ids)
            and not (
                evidence_intent(question) == "comparison"
                and is_document_level_query(question)
                and len(distinct_files) >= 2
            )
        ):
            return {
                "question": question,
                "answer": INSUFFICIENT_EVIDENCE,
                "sources": [],
                "retrieved_sources": sources,
                "model": model,
                "grounded": False,
                "answer_verified": False,
                "verification_status": "abstained",
            }
        excerpt = (
            _comparison_excerpts(question, sources, model)
            or _aim_excerpt(question, chunks, model)
            or _section_excerpts(question, sources, model)
            or _field_excerpt(question, sources, model)
        )
        if excerpt:
            excerpt["generation_status"] = "verification_failed"
            return excerpt
        return {"question": question, "answer": INSUFFICIENT_EVIDENCE,
                "sources": [], "retrieved_sources": sources, "model": model,
                "grounded": False, "answer_verified": False,
                "verification_status": "unverified"}

    # Only citations actually used in the answer appear as supporting sources.
    cited = {i for group in _application_citation_groups(answer, ids) for i in group}
    return {"question": question, "answer": answer,
            "sources": [source for source in sources if source["citation_id"] in cited],
            "model": model, "grounded": True, "answer_verified": True,
            "verification_status": "verified"}
