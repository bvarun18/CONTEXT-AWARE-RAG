"""Select traceable passages for each requested aspect of a question."""
import re

STOP = set("what are is the in this of and to for a an how does do with project paper which explain describe used use key".split())


def is_document_level_query(question: str) -> bool:
    """Return True when the user explicitly asks about uploaded/selected files as a group."""
    return bool(
        re.search(
            r"\b(?:all|every|each|both|these|those|selected|uploaded|given|chosen|available|multiple|two|three|four)\b"
            r"(?:\s+(?:of|the|these|those|uploaded|selected|given|available|research|two|three|four)){0,4}\s+"
            r"(?:papers?|documents?|docs?|files?|projects?|studies|reports?|articles?)\b"
            r"|\b(?:across|between|among)\s+(?:the\s+|all\s+|these\s+|multiple\s+|uploaded\s+|selected\s+)?(?:research\s+)?(?:papers?|documents?|docs?|files?|projects?|studies|reports?|articles?)\b"
            r"|\b(?:compare|comparison|differences?|similarities)\b.{0,40}\b(?:the\s+|all\s+|these\s+|proposed\s+)?(?:research\s+)?(?:papers?|documents?|docs?|files?|projects?|studies|architectures?)\b"
            r"|\b(?:compare|comparison|difference|differences|versus|vs\.?)\b.{0,60}\.(?:pdf|docx?|txt|html?|md)\b"
            r"|\bwhich\s+(?:research\s+)?(?:papers?|documents?|docs?|studies|projects?)\b"
            r"|\bcompare\s+(?:the\s+)?(?:two|three|four|all)\b",
            question,
            re.I,
        )
    )

def evidence_intent(question: str) -> str:
    """Distinguish prior work, proposed methods and future work."""
    if re.search(r"\b(compare|comparison|difference|differences|differ|different|similarities|same(?:\s+as)?|identical|better\s+than|worse\s+than|conflict\w*|disagree\w*|contradict\w*|inconsistent|distinguish|versus|vs\.?|more effective|strongest)\b", question, re.I):
        return "comparison"
    if re.search(r"\bhow\b.*\b(?:evaluat\w*|test\w*|assess\w*)\b", question, re.I):
        return "evaluation_plan"
    if re.search(r"\b(?:research\s+gaps?|gaps?)\b", question, re.I):
        return "existing"
    if re.search(
        r"\b(?:what|which)\s+(?:\w+\s+){0,2}(?:issue|problem|challenge|gap|limitation)s?\b"
        r".*\b(?:solv|address|tackl|overcom|mitigat)\w*\b",
        question,
        re.I,
    ) and not re.search(r"\b(?:how|technolog|method|technique|approach|plan|tool|module)s?\b", question, re.I):
        return "existing"
    if re.search(r"\b(?:struggl\w*|limitations?|weaknesses?)\b", question, re.I) and not re.search(
        r"overcome|improv|address|solv", question, re.I
    ):
        return "existing"
    if re.search(r"\bfuture\b|further work|next steps?|future scope", question, re.I):
        return "future"
    if re.search(r"\b(existing|conventional|traditional|previous|prior)\b", question, re.I):
        if re.search(r"\bin (?:the )?existing\b|\bexisting (?:model|system|one|approach)\b", question, re.I) and not re.search(r"overcome|improv|address", question, re.I):
            return "existing"
        if not re.search(r"overcome|improv|address|solv", question, re.I):
            return "existing"
    if re.search(r"\b(datasets?|benchmarks?|corpora|corpus)\b", question, re.I) and not re.search(
        r"\b(results?|findings?|outcomes?|accuracy|scores?)\b", question, re.I
    ):
        return "datasets"
    if re.search(r"finding|result|outcome|evaluat|performance|evidence", question, re.I):
        return "results"
    if re.search(r"technolog|method|technique|rerank|improv|tradition|approach|enhancement|overcome|solv|tackl|address|mitigat", question, re.I):
        return "methods"
    if re.search(r"aim|objective|purpose|goal|contribution|describe|overview|about|summari[sz]e|needed|motivation|why\b", question, re.I):
        return "overview"
    return "general"

SECTION_PREFERENCES = {
    "future": ("future scope", "future work", "future", "conclusion"),
    "existing": ("research gap", "literature survey", "related work", "background", "limitations", "abstract", "introduction"),
    "results": ("result", "findings", "evaluation", "analysis"),
    "evaluation_plan": (
        "implementation and testing plan",
        "testing plan",
        "evaluation plan",
        "evaluation",
        "experiments",
        "methodology",
    ),
    "datasets": (
        "datasets",
        "dataset",
        "benchmarks",
        "benchmark",
        "tasks and datasets",
        "corpora",
        "corpus",
        "experimental setup",
        "experiments",
    ),
    "methods": (
        "methodology",
        "method",
        "evaluation strategies",
        "strategies",
        "system modules",
        "architecture",
        "implementation",
        "experimental setup",
        "framework",
        "overview",
        "training",
        "inference",
        "models",
        "proposed",
    ),
    "comparison": ("abstract", "introduction", "overview", "methodology", "method", "evaluation strategies"),
    "overview": ("abstract", "objectives", "contributions", "introduction", "conclusion"),
    "general": (),
}

def question_facets(question: str) -> list[str]:
    # Split explicit compound questions while keeping coordinated noun-phrase subjects
    # like "What technologies and methods are used in the proposed system?" intact.
    cleaned = question.strip()
    parts = re.split(
        r"\s+and\s+(?="
        r"(?:what|how|why|which)\b"
        r"|(?:explain|describe|summarize|compare)\b"
        r"|(?:the\s+)?(?:technologies|methods|results|findings|objectives|future\s+work|future\s+scope|future\s+enhancements|future\s+improvements)\b"
        r")",
        cleaned,
        flags=re.I,
    )
    valid = [part.strip(" ?") for part in parts if part.strip(" ?")]
    # Keep dependent follow-on clauses ("...and what evidence supports the comparison?")
    # attached to the main question instead of splitting into a stray facet.
    if (
        len(valid) == 2
        and re.search(r"\b(?:supports?\s+(?:the\s+|this\s+|that\s+)?(?:comparison|claim|conclusion|it)|the\s+comparison)\b", valid[1], re.I)
    ):
        return [cleaned.strip(" ?")]
    # Reject degenerate splits where a leading "What/Which <noun>" phrase has no verb
    # because the verb is shared across the coordinated subject after "and".
    if (
        len(valid) > 1
        and len(valid[0].split()) <= 3
        and re.match(r"^(?:what|which)\b", valid[0], re.I)
        and not re.match(r"^(?:what|how|why|which)\b", valid[1], re.I)
        and not re.search(
            r"\b(?:is|are|was|were|do|does|did|have|has|had|can|could|will|would|should|may|might)\b",
            valid[0],
            re.I,
        )
    ):
        return [cleaned.strip(" ?")]
    return valid or [cleaned]

def passage_key(chunk: dict) -> tuple:
    return (chunk.get("upload_id") or chunk.get("document_id"),
            chunk.get("chunk_id") or chunk.get("chunk_index") or chunk.get("text"))

def select_passages(
    facets: list[str],
    pools: list[list[dict]],
    limit: int,
    balance_documents: bool = False,
) -> list[dict]:
    """Round-robin ranked results so one part (or document) cannot crowd out another."""
    if limit < 1:
        return []
    # Allow callers to pass per-document pools for a single facet (e.g., comparison).
    if len(facets) == 1 and len(pools) > 1:
        effective_facets = facets * len(pools)
    else:
        effective_facets = facets
    ranked_pools = []
    for facet, pool in zip(effective_facets, pools):
        terms = set(re.findall(r"[a-z0-9]+", facet.lower())) - STOP
        intent = facet.lower()
        intent_type = evidence_intent(facet)
        headings = list(SECTION_PREFERENCES[intent_type])
        if intent_type == "overview" and re.search(r"\bobjectives?\b", facet, re.I):
            headings = ["objectives", "abstract", "introduction", "conclusion"]
        scored = []
        for rank, chunk in enumerate(pool):
            text = str(chunk.get("text") or "").strip()
            heading = " ".join(str(chunk.get("section_heading") or "").lower().split())
            excluded = (
                "references",
                "bibliography",
                "table of contents",
                "submitted by",
                "acknowledgments",
                "acknowledgements",
                "instructions and demonstrations",
                "list of instructions",
            )
            if (
                not text
                or heading == "recommendation"
                or any(x in heading for x in excluded)
            ):
                continue
            if "future" in heading and intent_type != "future" and "conclusion" not in heading:
                continue
            words = set(re.findall(r"[a-z0-9]+", text.lower()))
            overlap = len(terms & words) / max(1, len(terms))
            section = int(any(h in heading for h in headings))
            preference = next((len(headings) - i for i, h in enumerate(headings)
                               if h in heading), 0)
            # Prefer dedicated "Future Scope" / "Future Work" sections over
            # combined "Conclusion and Future Scope" summary chunks.
            if intent_type == "future":
                if heading in ("future scope", "future work", "future enhancements", "future improvements", "future"):
                    preference += 4.0
                elif "conclusion" in heading:
                    preference = max(0.0, preference - 2.5)
            # Lightly down-rank appendix sections for main-body queries unless
            # the user explicitly mentions appendix/details/parameters.
            asks_appendix = bool(re.search(r"\b(appendix|parameter|implementation detail|table\s+\d)\b", intent))
            appendix_penalty = (
                2.0
                if not asks_appendix
                and intent_type in ("overview", "methods", "results")
                and re.match(r"^(?:appendix|[a-i]\s+)", heading)
                else 0.0
            )
            # Down-rank related work / literature survey / background when the user asks
            # about the document's own methodology, results, or evaluation plan.
            related_work_penalty = (
                3.0
                if intent_type in ("methods", "results", "evaluation_plan")
                and any(
                    rw in heading
                    for rw in ("related work", "literature survey", "literature review", "background", "prior work")
                )
                else 0.0
            )
            # Lightly down-rank pure results/analysis sections when asking for methodology
            # so dedicated method/training/architecture/setup sections rank higher.
            results_in_methods_penalty = (
                1.5
                if intent_type == "methods"
                and any(tag in heading for tag in ("results", "analysis", "ablation"))
                and not any(tag in heading for tag in ("method", "training", "architecture", "setup", "overview", "framework"))
                else 0.0
            )
            purpose_bonus = 3.0 if "abstract" in heading and re.search(
                r"aim|purpose|goal|describe|overview|about|summari[sz]e", intent
            ) else 0.0
            # Keep generic "Results" heading boosts modest so they cannot override
            # stronger cross-encoder/topic matches (e.g., "4.5 Additional Results"
            # beating "4.1 Open-domain QA" for a Natural Questions query).
            # Likewise, for specific concept comparisons ("dense retrieval vs BM25"),
            # do not let Abstract/Introduction blindly outrank the section defining them.
            if intent_type == "results" and len(terms) > 1:
                heading_score = (0.45 * section + 0.15 * preference) * max(0.3, overlap)
            elif intent_type == "comparison" and not is_document_level_query(intent) and len(terms) > 1:
                heading_score = (0.35 * section + 0.1 * preference) * max(0.2, overlap)
            else:
                heading_score = 2.0 * section + preference
            # Rank position retains the hybrid retriever's semantic ordering.
            score = (
                1 / (rank + 1)
                + (1.2 if intent_type in ("results", "comparison") and len(terms) > 1 else 0.45) * overlap
                + heading_score
                + purpose_bonus
                - appendix_penalty
                - related_work_penalty
                - results_in_methods_penalty
            )
            scored.append((score, rank, chunk))
        scored.sort(key=lambda item: (-item[0], item[1]))
        ranked_pools.append([item[2] for item in scored])

    # For multi-document comparisons, interleave ranked passages per document
    # so one document cannot crowd out the others.
    if balance_documents and len(ranked_pools) == 1:
        by_doc: dict[str, list[dict]] = {}
        for chunk in ranked_pools[0]:
            doc_key = str(chunk.get("upload_id") or chunk.get("document_id") or "")
            by_doc.setdefault(doc_key, []).append(chunk)
        if len(by_doc) > 1:
            ranked_pools = list(by_doc.values())

    selected, seen = [], set()
    for rank in range(max((len(p) for p in ranked_pools), default=0)):
        for pool in ranked_pools:
            if rank >= len(pool):
                continue
            chunk = pool[rank]
            key = passage_key(chunk)
            if key not in seen:
                selected.append(chunk)
                seen.add(key)
                if len(selected) == limit:
                    return selected
    return selected
