
"""Deterministic query and intent analysis for context-aware retrieval."""

import re
from typing import Any


STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "being", "do", "does", "did", "what", "which", "who", "whom",
    "when", "where", "why", "how", "can", "could", "would",
    "should", "will", "shall", "may", "might", "must",
    "i", "we", "you", "they", "he", "she", "it", "this", "that",
    "these", "those", "my", "our", "your", "their",
    "and", "or", "but", "if", "then", "than", "as", "at", "by",
    "for", "from", "in", "into", "of", "on", "to", "with",
    "about", "between", "through", "using",
    "explain", "describe", "discuss", "define", "compare",
    "difference", "differences", "distinguish", "summarize",
    "summary", "list", "outline", "steps", "step",
    "role", "purpose", "function",
    "our", "proposed", "system", "project",
}


INTENT_REQUIREMENTS = {
    "definition": [
        "meaning or definition",
        "main characteristics",
        "purpose or use",
    ],
    "methodology": [
        "research methods and study design",
        "data, implementation, or experimental procedure where available",
        "how the proposed approach was evaluated",
    ],
    "findings": [
        "reported findings, results, or observations",
        "distinguish completed measurements from planned evaluation",
        "important outcomes and their supporting evidence",
    ],
    "conclusion": [
        "authors' conclusions and stated implications",
        "main contribution",
        "future work where available",
    ],
    "comparison": [
        "how each compared item works based on the excerpts",
        "key similarities and differences stated in the excerpts",
    ],
    "procedure": [
        "ordered steps or stages",
        "purpose of each step",
        "inputs and outputs where available",
    ],
    "summary": [
        "main ideas",
        "important supporting details",
        "overall conclusion",
    ],
    "list": [
        "requested items",
        "brief explanation of each item where available",
    ],
    "explanation": [
        "concept or process description",
        "how it works",
        "purpose and relevant details",
    ],
    "factual": [
        "specific fact requested",
        "direct supporting evidence",
    ],
    "general": [
        "information directly relevant to the question",
        "supporting evidence",
    ],
}


INTENT_GUIDANCE = {
    "definition": "Retrieve evidence defining the requested concept.",
    "methodology": "Retrieve evidence describing methods, design, or implementation.",
    "findings": "Retrieve reported results and discussion, not only planned experiments.",
    "conclusion": "Retrieve the authors' conclusion and stated future work.",
    "comparison": "Retrieve evidence covering each concept being compared.",
    "procedure": "Retrieve evidence describing the relevant steps or sequence.",
    "summary": "Retrieve evidence covering the main ideas and conclusions.",
    "list": "Retrieve evidence containing the requested items.",
    "explanation": "Retrieve evidence explaining the requested concept or process.",
    "factual": "Retrieve evidence directly supporting the requested fact.",
    "general": "Retrieve evidence relevant to the user's question.",
}


_COMMON_TYPOS = {
    "methodolgy": "methodology",
    "methodolgies": "methodologies",
    "methodoloy": "methodology",
    "methdology": "methodology",
    "retrival": "retrieval",
    "retreival": "retrieval",
    "retrive": "retrieve",
    "retrived": "retrieved",
    "tecnologies": "technologies",
    "technolgies": "technologies",
    "techinques": "techniques",
    "techniqes": "techniques",
    "architecure": "architecture",
    "evaluaton": "evaluation",
    "evalution": "evaluation",
    "differnce": "difference",
    "exisiting": "existing",
    "hybird": "hybrid",
    "comparision": "comparison",
    "summery": "summary",
    "enhancments": "enhancements",
    "traditonal": "traditional",
}


def normalize_query_text(query: str) -> str:
    """Fix common RAG/academic spelling typos without altering meaning."""
    if not isinstance(query, str):
        return query

    def _replace(match: re.Match[str]) -> str:
        word = match.group(0)
        fixed = _COMMON_TYPOS.get(word.casefold())
        if not fixed:
            return word
        if word.isupper():
            return fixed.upper()
        if word[0].isupper():
            return fixed.capitalize()
        return fixed

    return re.sub(r"[A-Za-z]+", _replace, query)


def _identify_intent(query: str) -> str:
    """Identify the primary intent using deterministic question patterns."""
    normalized = normalize_query_text(query).casefold().strip()

    if re.search(
        r"\b(compare|comparison|difference|differences|differ|different|similarities|"
        r"same(?:\s+as)?|identical|equal|"
        r"better\s+than|worse\s+than|outperform\w*|superior|"
        r"conflict\w*|disagree\w*|contradict\w*|inconsistent|"
        r"distinguish|versus|vs\.?|more effective|strongest evidence)\b",
        normalized,
    ):
        return "comparison"

    if re.search(
        r"\b(methodology|methodologies|methods?|research design|study design|"
        r"experimental setup|materials and methods|"
        r"technolog(?:y|ies)|techniques?|architecture|evaluated?|evaluation|testing plan|"
        r"hybrid retrieval)\b",
        normalized,
    ) or re.search(
        r"\bhow\b.*\b(?:overcome|solves?|tackles?|addresses?|improves?|mitigates?|works?)\b",
        normalized,
    ):
        return "methodology"

    if re.search(
        r"\b(findings?|results?|outcomes?|observations?)\b",
        normalized,
    ):
        return "findings"

    if re.search(r"\b(conclusion|conclusions|future scope)\b", normalized):
        return "conclusion"

    if re.search(
        r"\b(steps|procedure|process|workflow|"
        r"how to|sequence|stages)\b",
        normalized,
    ) or normalized.startswith("how do i "):
        return "procedure"

    if re.search(r"\b(summarize|summary|overview)\b", normalized):
        return "summary"

    # Broad questions about a document usually seek its purpose and main ideas.
    if re.search(
        r"\b(?:aims?|goals?|objectives?|purposes?|contributions?)\b.*\b(?:papers?|documents?|stud(?:y|ies)|projects?|research|files?|docs?)\b"
        r"|\b(?:papers?|documents?|stud(?:y|ies)|projects?|research|files?|docs?)\b.*\b(?:about|describe|describes|aims?|purposes?|objectives?|goals?)\b"
        r"|\b(?:what|which)\s+(?:does|do)\s+(?:the|this|these|all)\s+(?:papers?|documents?|stud(?:y|ies)|projects?)\s+(?:describe|discuss|cover)\b",
        normalized,
    ):
        return "summary"

    if re.search(r"\b(list|enumerate|name)\b", normalized):
        return "list"

    if re.search(
        r"\b(define|definition|meaning)\b",
        normalized,
    ) or re.match(r"what is\b", normalized):
        return "definition"

    if re.search(
        r"\b(explain|describe|elaborate|how does|how do|"
        r"why does|why do|role|purpose|function)\b",
        normalized,
    ):
        return "explanation"

    if normalized.startswith(("who ", "when ", "where ")):
        return "factual"

    return "general"


def _extract_key_concepts(query: str) -> list[str]:
    """Extract meaningful query terms while preserving their order."""
    tokens = re.findall(r"[a-z0-9][a-z0-9._+-]*", query.casefold())

    concepts = []
    seen = set()

    for token in tokens:
        if token in STOP_WORDS or len(token) < 2:
            continue

        if token not in seen:
            concepts.append(token)
            seen.add(token)

    return concepts


def detect_ambiguity(query: str) -> str | None:
    """Return a clarification prompt for genuinely ambiguous standalone questions."""
    if not isinstance(query, str):
        return None
    cleaned = " ".join(normalize_query_text(query).casefold().strip(" ?!.,;:'\"").split())
    if not cleaned:
        return None

    if re.fullmatch(
        r"(?:please\s+)?(?:explain|describe|clarify|elaborate|tell\s+me\s+(?:more\s+)?about|summarize|what\s+is|about)\s+"
        r"(?:this|it|that|this\s+one|that\s+one|the\s+above)",
        cleaned,
    ):
        return (
            "Your question is a bit broad—which part of the uploaded document(s) would you like "
            "explained (for example: objective, methodology, architecture, technologies, limitations, or results)?"
        )

    if re.fullmatch(
        r"(?:tell\s+me\s+)?(?:the\s+)?main\s+(?:thing|point|idea|part)|what\s+is\s+(?:the\s+)?main\s+thing",
        cleaned,
    ):
        return (
            "Could you clarify what you mean by the 'main thing'—do you want the overall objective/summary, "
            "the proposed methodology, or the key findings?"
        )

    if re.fullmatch(
        r"what\s*(?:is|'s)\s+(?:good|best|bad|wrong|special|useful|new)\s+(?:in|about)\s+(?:this|it|that)(?:\s+(?:project|paper|system|document))?",
        cleaned,
    ):
        return (
            "Could you clarify which aspect you want evaluated—for example, key contributions/objectives, "
            "advantages over conventional approaches, or reported evaluation results?"
        )

    if re.fullmatch(
        r"is\s+(?:it|this|this\s+(?:project|system|model))\s+(?:actually\s+)?working(?:\s+(?:well|properly))?",
        cleaned,
    ):
        return (
            "Could you clarify whether you are asking about how the proposed design works "
            "or whether completed experimental results are reported in the uploaded document(s)?"
        )

    if re.search(r"\b(?:other|another|some|different)\s+(?:ai|ais|model|models|system|systems|chatbot|chatbots|tool|tools)\b", cleaned) and not re.search(
        r"\b(?:fixed[- ]size|dense|sparse|bm25|faiss|rag|traditional|conventional|baseline|self[- ]rag|dpr|ragas|chatgpt|gemini|gpt)\b",
        cleaned,
    ):
        return (
            "Which specific AI system or uploaded document would you like to compare against? "
            "Please name it explicitly so I can check the uploaded documents for evidence."
        )

    return None


def analyze_query(query: str) -> dict[str, Any]:
    """
    Analyze a user query and return structured retrieval guidance.

    Applies lightweight typo normalization for intent and concept extraction
    while keeping the original user wording in `original_query`.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    normalized_query = normalize_query_text(query.strip())
    intent = _identify_intent(normalized_query)
    concepts = _extract_key_concepts(normalized_query)

    return {
        "original_query": query.strip(),
        "normalized_query": normalized_query,
        "intent": intent,
        "key_concepts": concepts,
        "information_requirements": INTENT_REQUIREMENTS[intent].copy(),
        "context_guidance": INTENT_GUIDANCE[intent],
    }
