
import math
import re


# ============================================================
# 1. MORNINGSTAR ECONOMIC MOAT FRAMEWORK
# ============================================================

MOAT_CRITERIA = {
    "Intangible Assets": {
        "description": (
            "Brands, patents, proprietary technology, "
            "licenses, or intellectual property that "
            "create sustainable economic advantages."
        ),
        "questions": [
            "Does the asset create pricing power?",
            "Is the asset difficult to replicate?",
            "Is there evidence of sustained profitability?"
        ]
    },

    "Switching Costs": {
        "description": (
            "Financial, operational, technical, or "
            "organizational costs customers face "
            "when changing suppliers."
        ),
        "questions": [
            "What makes customers reluctant to switch?",
            "Are these costs measurable or documented?",
            "Could competitors reduce these costs?"
        ]
    },

    "Network Effect": {
        "description": (
            "A product or service becomes more valuable "
            "as the number of participants increases."
        ),
        "questions": [
            "Who are the network participants?",
            "How does network growth increase value?",
            "Is this a genuine network effect rather "
            "than simple market leadership?"
        ]
    },

    "Cost Advantage": {
        "description": (
            "The company can produce or deliver goods "
            "or services at a sustainably lower cost "
            "than comparable competitors."
        ),
        "questions": [
            "Is there evidence of lower unit costs?",
            "Is the advantage sustainable?",
            "Could competitors reproduce the advantage?"
        ]
    },

    "Efficient Scale": {
        "description": (
            "A market is efficiently served by "
            "a limited number of competitors, "
            "discouraging additional entry."
        ),
        "questions": [
            "Is the relevant market structurally limited?",
            "Would new entrants damage industry returns?",
            "Is the market protected by efficient scale "
            "rather than simply large company size?"
        ]
    }
}


# ============================================================
# 2. FINANCIAL DATA PARSING
# ============================================================

def parse_financial_metrics(financial_data):
    """
    Extract simple numerical financial metrics
    from get_stock_info output.

    No web requests and no LLM calls.
    """

    result = {}

    if not isinstance(financial_data, str):
        return result

    for line in financial_data.splitlines():

        if ":" not in line:
            continue

        key, value = line.split(":", 1)

        result[key.strip()] = value.strip()

    return result


def safe_float(value):
    """
    Parse numeric values without inventing data.
    """

    if value is None:
        return None

    cleaned = (
        str(value)
        .replace(",", "")
        .replace("$", "")
        .strip()
    )

    if cleaned.lower() in {
        "",
        "n/a",
        "none",
        "nan",
        "inf",
        "-inf"
    }:
        return None

    try:
        number = float(cleaned)

        if not math.isfinite(number):
            return None

        return number

    except (TypeError, ValueError):
        return None


# ============================================================
# 3. VALIDATE P/E AND EPS
# ============================================================

def evaluate_valuation_inputs(financial_data):
    """
    Check whether basic valuation inputs exist.

    This function does NOT decide whether
    a stock is overvalued or undervalued.
    """

    metrics = parse_financial_metrics(
        financial_data
    )

    price = safe_float(
        metrics.get("Current Price")
    )

    trailing_pe = safe_float(
        metrics.get("Trailing P/E")
    )

    trailing_eps = safe_float(
        metrics.get("Trailing EPS")
    )

    warnings = []

    if price is None or price <= 0:
        warnings.append(
            "Current Price is missing or invalid."
        )
        price = None

    if trailing_pe is None or trailing_pe <= 0:
        warnings.append(
            "Trailing P/E is missing or invalid."
        )
        trailing_pe = None

    if trailing_eps is None or trailing_eps <= 0:
        warnings.append(
            "Trailing EPS is missing, zero, or negative. "
            "A conventional positive P/E comparison "
            "may not be appropriate."
        )
        trailing_eps = None

    if (
        price is not None
        and trailing_pe is not None
        and trailing_eps is not None
    ):

        implied_pe = price / trailing_eps

        difference = abs(
            implied_pe - trailing_pe
        ) / trailing_pe

        if difference > 0.15:
            warnings.append(
                "Reported P/E and Price/EPS differ "
                "by more than 15%. Check data timing, "
                "earnings definitions, or adjustments."
            )

    return {
        "price": price,
        "trailing_pe": trailing_pe,
        "trailing_eps": trailing_eps,
        "peer_pe": None,
        "valuation_status": "NOT_EVALUATED",
        "warnings": warnings
    }


# ============================================================
# 4. OPTIONAL RELATIVE VALUATION
# ============================================================

def relative_pe_valuation(
    price,
    eps,
    peer_pe,
    peer_source=None
):
    """
    Calculate an illustrative relative P/E comparison.

    peer_pe must be supplied explicitly
    from documented comparable-company data.

    No automatically invented benchmark.
    """

    price = safe_float(price)
    eps = safe_float(eps)
    peer_pe = safe_float(peer_pe)

    if (
        price is None
        or eps is None
        or peer_pe is None
        or price <= 0
        or eps <= 0
        or peer_pe <= 0
    ):

        return {
            "status": "NOT_EVALUATED",
            "reference_price": None,
            "difference_pct": None,
            "reason": (
                "Valid stock price, positive EPS, "
                "and documented comparable P/E "
                "are all required."
            )
        }

    if not peer_source:

        return {
            "status": "NOT_EVALUATED",
            "reference_price": None,
            "difference_pct": None,
            "reason": (
                "Comparable P/E lacks a documented "
                "source. Comparison was not performed."
            )
        }

    reference_price = eps * peer_pe

    difference_pct = (
        (price / reference_price) - 1
    ) * 100

    return {
        "status": "RELATIVE_COMPARISON_ONLY",
        "reference_price": round(
            reference_price, 2
        ),
        "difference_pct": round(
            difference_pct, 2
        ),
        "peer_pe": peer_pe,
        "peer_source": peer_source,
        "reason": (
            "This is an illustrative P/E comparison, "
            "not an intrinsic value estimate. "
            "Differences in growth, risk, accounting, "
            "and cash flows must be assessed."
        )
    }


# ============================================================
# 5. FORMAT VALUATION DATA FOR AI
# ============================================================

def format_valuation_context(financial_data):

    data = evaluate_valuation_inputs(
        financial_data
    )

    lines = [
        "VALUATION INPUT VALIDATION",
        "",
        f"Current Price: {data['price']}",
        f"Trailing P/E: {data['trailing_pe']}",
        f"Trailing EPS: {data['trailing_eps']}",
        f"Valuation status: {data['valuation_status']}",
        "",
        "Comparable-company P/E: NOT PROVIDED",
        "Intrinsic value estimate: NOT PROVIDED",
        "",
        "A stock cannot be classified as "
        "undervalued or overvalued from "
        "P/E alone without a defensible benchmark.",
        "",
    ]

    if data["warnings"]:
        lines.append("DATA QUALITY WARNINGS:")

        for warning in data["warnings"]:
            lines.append("- " + warning)

    return "\n".join(lines)


# ============================================================
# 6. VALUE INVESTOR PROMPT
# ============================================================


def build_value_investor_prompt():
    """
    Concise, evidence-based Value Investor report.

    Keeps original author's:
    - Valuation
    - SWOT
    - Competitive Moat

    Adds explicit overall moat and valuation conclusions.
    No LLM invocation here.
    """

    return """
You are a professional Value Investor analyzing
the long-term business quality and stock valuation
of the company.

FINANCIAL DATA:
{financial_data}

RETRIEVED SOURCES:
{context_formatted}

GENERAL REQUIREMENTS:
- Write approximately 450-600 words.
- Use exactly the four sections below.
- Be concise, analytical, and evidence-based.
- Do not repeat the same facts across sections.
- Do not add lengthy introductory paragraphs.
- Treat snippets as unverified leads, not proof.
- Cite material factual claims using [1], [2], etc.
- Never fabricate facts, quotations, or sources.
- Clearly distinguish evidence from assumptions.
- Do not make an unsupported buy/sell recommendation.

==================================================
1. VALUATION ANALYSIS
==================================================

Report briefly:
- Current Price
- Trailing P/E
- Trailing EPS
- Relevant peer multiples or intrinsic value,
  only when documented.

Give ONE valuation conclusion:

UNDERVALUED / FAIRLY VALUED /
OVERVALUED / NOT EVALUATED

A valuation judgment requires an appropriate
benchmark and defensible comparison.

If no suitable benchmark exists, choose
NOT EVALUATED.

Do not label a stock cheap merely because
its P/E appears low.

Keep this section to approximately 80-110 words.

==================================================
2. SWOT ANALYSIS
==================================================

Preserve the four original SWOT categories:

STRENGTHS:
- Two concise, material points.

WEAKNESSES:
- Two concise, material points.

OPPORTUNITIES:
- Two concise, material points.

THREATS:
- Two concise, material points.

Cite sources for company-specific claims.
Mark unsupported possibilities as hypotheses.

Do not repeat detailed SWOT analysis
in the Economic Moat section.

SWOT identifies business conditions and risks.
Economic Moat evaluates the durability of
structural competitive advantages.

The same fact may appear in both sections
only when the analytical purpose is different.

Do not repeat descriptions or financial figures.
Explain the causal mechanism of each moat source.

In the Final Verdict, summarize conclusions only.
Do not restate the SWOT table or five moat criteria.


==================================================
3. ECONOMIC MOAT ASSESSMENT
==================================================

Use the five Morningstar moat-source categories:

1. Intangible Assets
2. Switching Costs
3. Network Effect
4. Cost Advantage
5. Efficient Scale

Present one compact Markdown table:

| Moat Source | Key Evidence | Evidence Status |

For Evidence Status use exactly:

SUPPORTED:
Relevant evidence supports the advantage,
but long-term durability is not automatically proven.

MIXED:
Supporting and contrary evidence both matter.

INSUFFICIENT_EVIDENCE:
Available data cannot support a defensible conclusion.

Assess the relevance of evidence to each
specific moat source. High revenue or company
size alone does not prove a durable moat.

After the table, give ONE overall conclusion:

WIDE MOAT / NARROW MOAT /
NO MOAT / INSUFFICIENT EVIDENCE

This must be YOUR provisional analytical assessment,
not an official Morningstar rating.

Evaluate whether competitive advantages can
plausibly sustain returns on invested capital
above the cost of capital for:

- Roughly 20 years for Wide Moat.
- Roughly 10 years for Narrow Moat.

Use actual ROIC and cost-of-capital evidence
when available. Never invent these metrics.

Do not classify the overall moat by counting
SUPPORTED categories.

If durability cannot be assessed responsibly,
choose INSUFFICIENT EVIDENCE.

Explain the distinction between:

- Evidence supporting an existing advantage.
- Evidence supporting the long-term durability
  of economic profits.

A SUPPORTED moat source is not proof
of a Wide or Narrow Moat rating.

If an overall rating is provisional,
state what additional financial or
competitive evidence is needed.


Briefly explain the two strongest advantages,
the strongest counterargument, and limitations.

==================================================
4. FINAL VALUE INVESTOR VERDICT
==================================================

Use exactly this concise format:

Economic Moat: [one overall moat conclusion]

Valuation: [one valuation conclusion]

Investment View: [3-4 sentences explaining
business quality, valuation, the decisive
evidence, and the major remaining uncertainty.]

Ensure these labels are consistent with
your preceding analysis.

IMPORTANT:
Business quality and share valuation
are separate questions.

Do not turn an unverified source claim
into an established fact.

This is educational research,
not personalized financial advice.
"""
