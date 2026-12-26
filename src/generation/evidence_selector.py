
"""Select complementary, question-relevant evidence passages."""

import json
import re
import urllib.error
import urllib.request
from typing import Any


DEFAULT_SELECTOR_MODEL = "llama3.1:8b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
SELECTOR_TIMEOUT = 180


def _call_selector_model(
    prompt: str,
    model: str = DEFAULT_SELECTOR_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = SELECTOR_TIMEOUT,
) -> str:
    """Call the local Ollama model for evidence selection."""

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
    }

    request = urllib.request.Request(
        ollama_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))

    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ollama evidence selection HTTP error: "
            f"status={exc.code}, reason={exc.reason}, "
            f"body={error_body[:2000]}"
        ) from exc

    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Ollama evidence selection request failed: {exc.reason!r}"
        ) from exc

    except TimeoutError as exc:
        raise RuntimeError(
            f"Ollama evidence selection timed out after {timeout} seconds."
        ) from exc

    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "Ollama returned invalid JSON during evidence selection."
        ) from exc

    output = result.get("response", "").strip()

    if not output:
        raise RuntimeError("Evidence selector returned an empty response.")

    return output


def _format_sections(candidate: dict[str, Any]) -> list[str]:
    """Extract section headings consistently."""

    sections = (
        candidate.get("section_headings")
        or candidate.get("section_heading")
        or []
    )

    if isinstance(sections, str):
        return [sections]

    return [str(section) for section in sections]


def _build_evidence_blocks(
    candidates: list[dict[str, Any]],
) -> str:
    """Build evidence blocks with document and structural metadata."""

    evidence_blocks = []

    for index, candidate in enumerate(candidates, start=1):
        if not isinstance(candidate, dict):
            raise ValueError("Every candidate must be a dictionary.")

        passage = str(
            candidate.get("text")
            or candidate.get("context_text")
            or ""
        )

        sections = _format_sections(candidate)
        pages = candidate.get("page_numbers") or []

        filename = (
            candidate.get("file_name")
            or candidate.get("filename")
            or "Unknown document"
        )

        evidence_blocks.append(
            f"PASSAGE ID: {index}\n"
            f"DOCUMENT: {filename}\n"
            f"SECTION: {sections}\n"
            f"PAGES: {pages}\n"
            f"TEXT:\n{passage}"
        )

    return "\n\n".join(evidence_blocks)


def _build_selection_prompt(
    question: str,
    evidence: str,
    candidate_count: int,
    information_requirements: list[str] | None = None,
) -> str:
    """Build a question-focused evidence selection prompt."""
    requirements_text = (
        "\n".join(
            f"- {item}" for item in information_requirements
        )
        if information_requirements
        else "Answer the question using directly relevant evidence."
    )

    valid_ids = list(range(1, candidate_count + 1))
    valid_ids_text = ", ".join(str(item) for item in valid_ids)

    return f"""You are an academic evidence selection system.

Select only passages that directly provide evidence needed to answer
the user's question.

QUESTION:
{question}

INFORMATION REQUIREMENTS:
{requirements_text}

Select evidence that collectively covers these requirements
where the available passages support them. Do not invent missing information.

CANDIDATE PASSAGES:
{evidence}

VALID PASSAGE IDs:
{valid_ids_text}

SELECTION RULES:

1. Read the question carefully and identify exactly what it asks.
2. Select passages that directly support an answer.
3. Select complementary passages when multiple passages are necessary.
4. Do not select passages merely because they mention similar terminology.
5. Do not use outside knowledge to justify a selection.
6. If none of the passages provides useful evidence, return an empty list.
7. Use only the numeric passage IDs listed under VALID PASSAGE IDs.
8. Never invent an ID or select an ID that is not listed.
9. Do not return strings in place of numeric IDs.
10. Do not include duplicate IDs.

OUTPUT FORMAT:

Return JSON only, using exactly this structure:

{{"selected_ids": [1]}}

For no relevant evidence, return:

{{"selected_ids": []}}

The valid IDs for this request are exactly:
{valid_ids_text}
"""


def _build_retry_prompt(
    original_prompt: str,
    raw_output: str,
    candidate_count: int,
) -> str:
    """Ask the model to correct an invalid selection."""

    valid_ids = list(range(1, candidate_count + 1))
    valid_ids_text = ", ".join(str(item) for item in valid_ids)

    return f"""Your previous evidence selection was invalid.

ORIGINAL SELECTION TASK:
{original_prompt}

YOUR INVALID RESPONSE:
{raw_output}

VALID PASSAGE IDs:
{valid_ids_text}

Correct the selection.

Rules:
- Select only IDs from the valid ID list above.
- IDs must be JSON integers, not strings.
- Do not invent IDs.
- Do not include duplicate IDs.
- If no passage is relevant, return an empty list.
- Return JSON only.
- Do not provide an explanation.

Required JSON structure:

{{"selected_ids": []}}

The only valid passage IDs are:
{valid_ids_text}
"""


def _parse_selection_response(
    raw_output: str,
    candidate_count: int,
) -> list[int]:
    """Parse and strictly validate the selector's JSON response."""

    try:
        parsed = json.loads(raw_output)

    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_output, re.DOTALL)

        if not match:
            raise ValueError(
                "Evidence selector did not return valid selection JSON."
            )

        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Evidence selector returned malformed selection JSON."
            ) from exc

    if not isinstance(parsed, dict):
        raise ValueError("Selection response must be a JSON object.")

    selected_ids = parsed.get("selected_ids")

    if not isinstance(selected_ids, list):
        raise ValueError(
            "Selection must contain a selected_ids list."
        )

    if any(
        not isinstance(item, int)
        or isinstance(item, bool)
        or item < 1
        or item > candidate_count
        for item in selected_ids
    ):
        raise ValueError(
            f"Selector returned invalid passage IDs: "
            f"{selected_ids!r}; candidate_count={candidate_count}"
        )

    # Remove duplicate IDs while preserving their original order.
    return list(dict.fromkeys(selected_ids))


def select_relevant_evidence(
    question: str,
    candidates: list[dict[str, Any]],
    model: str = DEFAULT_SELECTOR_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    information_requirements: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Select directly relevant and complementary evidence passages.

    Original candidate dictionaries and their metadata are preserved.
    Invalid model selections receive one correction attempt.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")

    if not isinstance(candidates, list):
        raise ValueError("Candidates must be a list.")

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

    if not candidates:
        return []

    evidence = _build_evidence_blocks(candidates)

    prompt = _build_selection_prompt(
        question=question,
        evidence=evidence,
        candidate_count=len(candidates),
        information_requirements=information_requirements,
    )

    # First selection attempt.
    raw_output = _call_selector_model(
        prompt=prompt,
        model=model,
        ollama_url=ollama_url,
    )

    try:
        selected_ids = _parse_selection_response(
            raw_output=raw_output,
            candidate_count=len(candidates),
        )

    except ValueError as first_error:
        # One controlled retry with the exact valid IDs.
        retry_prompt = _build_retry_prompt(
            original_prompt=prompt,
            raw_output=raw_output,
            candidate_count=len(candidates),
        )

        retry_output = _call_selector_model(
            prompt=retry_prompt,
            model=model,
            ollama_url=ollama_url,
        )

        try:
            selected_ids = _parse_selection_response(
                raw_output=retry_output,
                candidate_count=len(candidates),
            )

        except ValueError as retry_error:
            raise ValueError(
                "Evidence selector failed validation after one retry. "
                f"First error: {first_error}. "
                f"Retry error: {retry_error}."
            ) from retry_error

    # Preserve original retrieval order and all original metadata.
    # Context expansion is handled separately by the retriever.
    selected_set = set(selected_ids)

    return [
        candidate
        for index, candidate in enumerate(candidates, start=1)
        if index in selected_set
    ]
