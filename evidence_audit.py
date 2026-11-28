
import re


# ============================================================
# 1. CITATION PATTERNS
# ============================================================

# Supported numeric citations:
# [1], [2], [Source 3], [source 4]
CITATION_PATTERN = re.compile(
    r"\[(?:Source\s*)?(\d+)\]",
    flags=re.IGNORECASE,
)

# External recent-event references:
# [Recent Event 1], [Recent Events 2]
EVENT_PATTERN = re.compile(
    r"\[Recent Events?\s+(\d+)\]",
    flags=re.IGNORECASE,
)

URL_PATTERN = re.compile(
    r"https?://[^\s<>\]\)\"']+",
    flags=re.IGNORECASE,
)

NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z])[-+]?\$?\d[\d,]*(?:\.\d+)?%?"
)

WORD_PATTERN = re.compile(
    r"[A-Za-z][A-Za-z0-9_-]*"
)

STOP_WORDS = {
    "the", "and", "for", "with", "from",
    "that", "this", "have", "has", "had",
    "were", "was", "are", "its", "their",
    "than", "into", "over", "under",
    "about", "which", "while", "based",
    "company", "companies", "business",
    "financial", "reported", "source",
    "sources", "evidence", "analysis",
    "investor", "investment", "market",
    "value", "could", "would", "should",
    "may", "can", "also", "they", "them",
    "these", "those", "approximately",
    "potential", "current", "recent",
    "there", "where", "when", "what",
    "such", "some", "more", "most",
}


# ============================================================
# 2. SPLIT REPORT INTO AUDITABLE STATEMENTS
# ============================================================

def split_report_statements(
    report_text,
    max_statements=30
):
    """
    Extract substantive report lines.

    Includes Markdown table rows containing analysis.
    Skips headings, separators, and very short labels.

    No LLM calls.
    """

    statements = []

    for raw_line in str(
        report_text or ""
    ).splitlines():

        line = raw_line.strip()

        if not line:
            continue

        if line.startswith("#"):
            continue

        # Markdown horizontal separators
        if re.fullmatch(r"[-_*=\s]{3,}", line):
            continue

        # Markdown table formatting
        if line.startswith("|"):

            cells = [
                cell.strip()
                for cell in line.strip("|").split("|")
            ]

            # Skip table separator rows
            if all(
                re.fullmatch(r":?-{2,}:?", cell or "")
                for cell in cells
            ):
                continue

            # Skip table header rows
            normalized = " ".join(cells).lower()

            if (
                "moat source" in normalized
                and "evidence status" in normalized
            ):
                continue

            line = " | ".join(cells)

        line = re.sub(
            r"^\s*[-*•]\s+",
            "",
            line
        )

        line = re.sub(
            r"^\s*\d+[.)]\s+",
            "",
            line
        )

        if len(line) < 35:
            continue

        statements.append(line[:2000])

        if (
            max_statements is not None
            and len(statements) >= max_statements
        ):
            break

    return statements


# ============================================================
# 3. EXTRACT CITATIONS
# ============================================================

def extract_references(statement):
    """
    Recognize:
    - Numeric citations
    - Recent Event references
    - Direct URLs

    A recognized reference is not automatically
    a verified source.
    """

    numeric_ids = sorted({
        int(value)
        for value in CITATION_PATTERN.findall(
            statement
        )
    })

    event_ids = sorted({
        int(value)
        for value in EVENT_PATTERN.findall(
            statement
        )
    })

    urls = []

    for match in URL_PATTERN.findall(statement):

        url = match.rstrip(
            ".,;:!?"
        )

        if url not in urls:
            urls.append(url)

    return {
        "citation_ids": numeric_ids,
        "event_ids": event_ids,
        "urls": urls,
    }


# ============================================================
# 4. LANGCHAIN SOURCE DETAILS
# ============================================================

def get_source_details(source):
    """
    Read metadata from LangChain Document.

    Numeric reference [1] maps to sources[0]
    within the corresponding Agent report.
    """

    if isinstance(source, dict):
        metadata = source.get(
            "metadata", {}
        ) or {}

        content = source.get(
            "page_content",
            source.get("content", "")
        )

    else:
        metadata = getattr(
            source, "metadata", {}
        ) or {}

        content = getattr(
            source, "page_content", ""
        )

    return {
        "title": str(
            metadata.get("title", "N/A")
        ),
        "url": str(
            metadata.get(
                "source",
                metadata.get("url", "")
            )
        ),
        "published": str(
            metadata.get(
                "published", "Not verified"
            )
        ),
        "evidence_type": str(
            metadata.get(
                "evidence_type", "unknown"
            )
        ),
        "content": str(content or ""),
    }


# ============================================================
# 5. LIGHTWEIGHT TEXT RELEVANCE CHECK
# ============================================================

def meaningful_tokens(text):
    """
    Extract informative English tokens.

    This is lexical matching only,
    not semantic entailment.
    """

    # Remove citation markers and URLs
    cleaned = CITATION_PATTERN.sub(
        " ", str(text or "")
    )

    cleaned = EVENT_PATTERN.sub(
        " ", cleaned
    )

    cleaned = URL_PATTERN.sub(
        " ", cleaned
    )

    tokens = {
        token.lower()
        for token in WORD_PATTERN.findall(cleaned)
        if (
            len(token) >= 4
            and token.lower() not in STOP_WORDS
        )
    }

    return tokens


def normalize_number(value):
    """
    Normalize simple number strings for comparison.
    """

    return (
        str(value)
        .replace("$", "")
        .replace(",", "")
        .strip()
    )


def check_text_support(statement, source_text):
    """
    Conservative lexical screening.

    Outcomes:
    - TEXT_OVERLAP_FOUND
    - NO_CLEAR_TEXT_MATCH
    - NOT_CHECKED

    TEXT_OVERLAP_FOUND is not factual verification.
    """

    if not source_text or len(
        source_text.strip()
    ) < 80:

        return {
            "status": "NOT_CHECKED",
            "reason": (
                "Source text is unavailable "
                "or too short."
            ),
        }

    statement_tokens = meaningful_tokens(
        statement
    )

    source_tokens = meaningful_tokens(
        source_text
    )

    if not statement_tokens:
        return {
            "status": "NOT_CHECKED",
            "reason": (
                "Statement has insufficient "
                "informative text."
            ),
        }

    overlap = (
        statement_tokens & source_tokens
    )

    overlap_ratio = (
        len(overlap) / len(statement_tokens)
    )

    # Extract numbers as auxiliary signals.
    statement_numbers = {
        normalize_number(number)
        for number in NUMBER_PATTERN.findall(
            statement
        )
    }

    source_numbers = {
        normalize_number(number)
        for number in NUMBER_PATTERN.findall(
            source_text
        )
    }

    missing_numbers = sorted(
        statement_numbers - source_numbers
    )

    # Lexical overlap threshold is a screening
    # heuristic, not a proven truth threshold.
    if (
        len(overlap) >= 2
        and overlap_ratio >= 0.25
    ):

        status = "TEXT_OVERLAP_FOUND"

        reason = (
            "Some important terms appear in "
            "the source text. This does not "
            "prove that the source supports "
            "the statement."
        )

    else:
        status = "NO_CLEAR_TEXT_MATCH"

        reason = (
            "Insufficient lexical overlap "
            "was found. Manual review is "
            "recommended; this does not "
            "prove the statement is false."
        )

    if missing_numbers:
        reason += (
            " Some numeric strings from the "
            "statement were not found verbatim "
            "in this source."
        )

    return {
        "status": status,
        "reason": reason,
        "overlap_ratio": round(
            overlap_ratio, 3
        ),
        "matched_terms": sorted(
            overlap
        )[:12],
        "missing_numeric_strings": (
            missing_numbers[:12]
        ),
    }


# ============================================================
# 6. CHECK A STATEMENT'S REFERENCES
# ============================================================

def check_citation(statement, sources):
    """
    Check reference existence, evidence type,
    and preliminary lexical relevance.

    External URLs and Recent Event markers
    are recognized but not independently verified.
    """

    sources = sources or []

    refs = extract_references(
        statement
    )

    citation_ids = refs["citation_ids"]
    event_ids = refs["event_ids"]
    urls = refs["urls"]

    external_references = []

    for event_id in event_ids:
        external_references.append({
            "type": "recent_event",
            "value": event_id,
            "status": "NOT_IN_SOURCE_LIST",
        })

    for url in urls:
        external_references.append({
            "type": "direct_url",
            "value": url,
            "status": "NOT_INDEPENDENTLY_VERIFIED",
        })

    # No recognizable references at all.
    if not (
        citation_ids
        or event_ids
        or urls
    ):

        return {
            "status": "NO_CITATION",
            "citation_ids": [],
            "matched_sources": [],
            "external_references": [],
            "reason": (
                "No recognized source reference "
                "was detected."
            ),
        }

    valid_sources = []
    invalid_ids = []

    for citation_id in citation_ids:

        if not (
            1 <= citation_id <= len(sources)
        ):
            invalid_ids.append(
                citation_id
            )
            continue

        source = get_source_details(
            sources[citation_id - 1]
        )

        text_match = check_text_support(
            statement,
            source["content"]
        )

        valid_sources.append({
            "citation_id": citation_id,
            "title": source["title"],
            "url": source["url"],
            "published": source["published"],
            "evidence_type": (
                source["evidence_type"]
            ),
            "excerpt": (
                source["content"][:350]
            ),
            "text_match": text_match,
        })

    if invalid_ids:
        status = "INVALID_CITATION"

        reason = (
            "Numeric citation IDs do not match "
            "the Agent's source list: "
            f"{invalid_ids}"
        )

    elif not citation_ids:
        status = "EXTERNAL_REFERENCE_UNVERIFIED"

        reason = (
            "A direct URL or Recent Event reference "
            "was found, but it was not independently "
            "verified by this audit."
        )

    else:
        evidence_types = {
            item["evidence_type"].lower()
            for item in valid_sources
        }

        if "search_snippet" in evidence_types:

            status = "SNIPPET_ONLY_OR_MIXED"

            reason = (
                "At least one citation references "
                "a search snippet rather than "
                "a fully extracted original document."
            )

        elif evidence_types == {
            "extracted_document"
        }:

            status = "DOCUMENT_CITED"

            reason = (
                "Extracted documents were referenced. "
                "Text matching is only preliminary "
                "and does not establish factual support."
            )

        else:
            status = "SOURCE_TYPE_UNKNOWN"

            reason = (
                "Citations exist, but their evidence "
                "types are unclear."
            )

    return {
        "status": status,
        "citation_ids": citation_ids,
        "matched_sources": valid_sources,
        "external_references": (
            external_references
        ),
        "reason": reason,
    }


# ============================================================
# 7. AUDIT ONE AGENT
# ============================================================

def audit_agent_report(
    agent_name,
    report,
    max_statements=30
):
    """
    Audit source traceability and basic
    text relevance without any LLM calls.

    Compatible with:
    {
        "answer": "...",
        "sources": [Document(...), ...]
    }
    """

    if not isinstance(report, dict):
        report = {
            "answer": str(report or ""),
            "sources": [],
        }

    answer = str(
        report.get("answer", "") or ""
    )

    sources = (
        report.get("sources", []) or []
    )

    # Count all eligible lines first.
    all_statements = split_report_statements(
        answer,
        max_statements=None
    )

    if max_statements is None:
        statements = all_statements
    else:
        statements = all_statements[
            :max_statements
        ]

    truncated_count = (
        len(all_statements)
        - len(statements)
    )

    counts = {
        "NO_CITATION": 0,
        "INVALID_CITATION": 0,
        "SNIPPET_ONLY_OR_MIXED": 0,
        "DOCUMENT_CITED": 0,
        "SOURCE_TYPE_UNKNOWN": 0,
        "EXTERNAL_REFERENCE_UNVERIFIED": 0,
    }

    findings = []

    for index, statement in enumerate(
        statements, 1
    ):

        result = check_citation(
            statement,
            sources
        )

        status = result["status"]

        counts[status] = (
            counts.get(status, 0) + 1
        )

        findings.append({
            "number": index,
            "statement": statement,
            "status": status,
            "citation_ids": (
                result["citation_ids"]
            ),
            "matched_sources": (
                result["matched_sources"]
            ),
            "external_references": (
                result["external_references"]
            ),
            "reason": result["reason"],
        })

    warnings = []

    if not sources:
        warnings.append(
            "No retrieved Agent source documents "
            "are available."
        )

    if not statements:
        warnings.append(
            "No substantive report statements "
            "were detected."
        )

    if truncated_count:
        warnings.append(
            f"{truncated_count} eligible statements "
            "were excluded due to the audit limit."
        )

    if counts["INVALID_CITATION"]:
        warnings.append(
            "Some numeric references do not "
            "match the Agent source list."
        )

    if counts["SNIPPET_ONLY_OR_MIXED"]:
        warnings.append(
            "Some statements cite search snippets."
        )

    if counts["EXTERNAL_REFERENCE_UNVERIFIED"]:
        warnings.append(
            "Some statements contain direct URLs "
            "or recent-event references not "
            "independently verified by this audit."
        )

    if counts["NO_CITATION"]:
        warnings.append(
            "Some statements have no recognized "
            "reference. Generic explanations may "
            "not require external citations."
        )

    mismatched = 0

    for finding in findings:
        for source in finding[
            "matched_sources"
        ]:

            if (
                source["text_match"]["status"]
                == "NO_CLEAR_TEXT_MATCH"
            ):
                mismatched += 1

    if mismatched:
        warnings.append(
            f"{mismatched} statement-source pairs "
            "have no clear lexical match. "
            "These require review, not automatic "
            "rejection."
        )

    return {
        "agent": agent_name,
        "total_statements": len(statements),
        "total_eligible_statements": (
            len(all_statements)
        ),
        "truncated_statements": (
            truncated_count
        ),
        "total_sources": len(sources),
        "counts": counts,
        "findings": findings,
        "warnings": warnings,
        "verification_level": (
            "CITATION_TRACEABILITY_"
            "AND_LEXICAL_SCREENING"
        ),
    }


# ============================================================
# 8. AUDIT ALL THREE RESEARCH AGENTS
# ============================================================

def audit_all_reports(
    market_outlook,
    value_analysis,
    devils_advocate
):
    """
    Preserve original API contract.

    No Gemini invocation.
    """

    return {
        "market_outlook": audit_agent_report(
            "Market Investor",
            market_outlook
        ),
        "value_analysis": audit_agent_report(
            "Value Investor",
            value_analysis
        ),
        "devils_advocate": audit_agent_report(
            "Devil's Advocate",
            devils_advocate
        ),
    }


# ============================================================
# 9. FORMAT AUDIT FOR LEAD ANALYST
# ============================================================

def format_audit_for_lead_analyst(
    audit_results
):
    """
    Summarize evidence limitations for
    Lead Analyst without flooding its context.

    No Gemini invocation here.
    """

    if not audit_results:
        return "Evidence audit unavailable."

    lines = [
        "EVIDENCE AUDIT SUMMARY",
        "",
        "IMPORTANT LIMITATIONS:",
        "- This audit checks citation traceability",
        "  and preliminary text overlap only.",
        "- It does not establish factual truth.",
        "- A matching source does not prove a claim.",
        "- Missing citations do not prove falsehood.",
        "- Recent Event markers and direct URLs",
        "  are not independently validated.",
        "",
    ]

    for key, result in audit_results.items():

        counts = result.get(
            "counts", {}
        )

        lines.extend([
            f"Agent: {result.get('agent', key)}",
            (
                "Statements inspected: "
                f"{result.get('total_statements', 0)}"
            ),
            (
                "Eligible statements: "
                f"{result.get('total_eligible_statements', 0)}"
            ),
            (
                "Excluded by audit limit: "
                f"{result.get('truncated_statements', 0)}"
            ),
            (
                "Numeric citation errors: "
                f"{counts.get('INVALID_CITATION', 0)}"
            ),
            (
                "Snippet-based statements: "
                f"{counts.get('SNIPPET_ONLY_OR_MIXED', 0)}"
            ),
            (
                "Extracted-document citations: "
                f"{counts.get('DOCUMENT_CITED', 0)}"
            ),
            (
                "Unverified external references: "
                f"{counts.get('EXTERNAL_REFERENCE_UNVERIFIED', 0)}"
            ),
            (
                "Statements without references: "
                f"{counts.get('NO_CITATION', 0)}"
            ),
        ])

        # Important issues, not every statement.
        flagged = []

        for finding in result.get(
            "findings", []
        ):

            has_weak_reference = (
                finding["status"] in {
                    "INVALID_CITATION",
                    "SNIPPET_ONLY_OR_MIXED",
                    "EXTERNAL_REFERENCE_UNVERIFIED",
                }
            )

            no_text_match = any(
                source.get(
                    "text_match", {}
                ).get("status")
                == "NO_CLEAR_TEXT_MATCH"
                for source in finding.get(
                    "matched_sources", []
                )
            )

            if (
                has_weak_reference
                or no_text_match
            ):
                flagged.append(
                    finding
                )

        for finding in flagged[:4]:

            lines.append(
                "REVIEW: "
                + finding["statement"][:260]
            )

            lines.append(
                "Diagnostic: "
                + finding["status"]
            )

        lines.append("")

    lines.extend([
        "LEAD ANALYST INSTRUCTIONS:",
        "- Give greater attention to material claims",
        "  with weak or unclear source support.",
        "- Treat lexical overlap as a screening signal",
        "  rather than proof.",
        "- Do not convert diagnostic counts into",
        "  confidence percentages.",
        "- Separate evidence, interpretation",
        "  and unresolved uncertainty.",
        "- Do not invent missing facts or sources.",
    ])

    return "\n".join(lines)
