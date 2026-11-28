
import datetime
import os
import re
import traceback

import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

from research_agent import ResearchAgent
from tools import get_stock_info
from display_utils import display_analysis
from verified_events import collect_verified_events
from evidence_audit import audit_all_reports


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Agent for Financial Moat Analysis",
    page_icon="🤖",
    layout="wide",
)

st.title("AI Agent for Financial Moat Analysis")

st.markdown(
    "Analyze a company's competitive advantages, valuation, "
    "market outlook, and risks using financial data, source "
    "documents, and multiple AI agents."
)


# ============================================================
# 2. SESSION STATE
# ============================================================

if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []

if "current_analysis_index" not in st.session_state:
    st.session_state.current_analysis_index = None

if "show_feedback_box" not in st.session_state:
    st.session_state.show_feedback_box = False


# ============================================================
# 3. FINANCIAL DATA HELPERS
# ============================================================

def parse_financial_data(raw):
    if not isinstance(raw, str) or raw.startswith("Error"):
        return {}

    output = {}

    for line in raw.splitlines():
        match = re.match(r"([^:]+):\s*(.*)", line)

        if match:
            output[match.group(1).strip()] = (
                match.group(2).strip()
            )

    return output


def as_number(value):
    try:
        return float(
            str(value).replace(",", "").replace("$", "")
        )
    except (TypeError, ValueError):
        return None


def format_large_number(value):
    number = as_number(value)

    if number is None:
        return "N/A"

    for threshold, suffix in (
        (1_000_000_000_000, "T"),
        (1_000_000_000, "B"),
        (1_000_000, "M"),
    ):
        if abs(number) >= threshold:
            return f"${number / threshold:,.2f}{suffix}"

    return f"${number:,.2f}"


def first_number(data, names):
    for name in names:
        number = as_number(data.get(name))

        if number is not None:
            return number

    return None


# ============================================================
# 4. SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ Configuration")

    google_api_key = st.text_input(
        "Enter your Google Gemini API Key",
        type="password"
    )

    st.markdown(
        "[Get a Gemini API key]"
        "(https://aistudio.google.com/app/apikey)"
    )

    st.divider()

    st.header("▶️ Run New Analysis")

    company_name_input = st.text_input(
        "Enter Company Name",
        "Apple"
    )

    stock_ticker_input = st.text_input(
        "Enter Stock Ticker",
        "AAPL"
    )

    run_button = st.button(
        "Run New Analysis",
        use_container_width=True,
        type="primary"
    )


# ============================================================
# 5. INITIALIZE EMBEDDINGS
# ============================================================

@st.cache_resource(show_spinner=False)
def get_embeddings():

    try:
        return HuggingFaceEmbeddings(
            model_name=(
                "sentence-transformers/all-MiniLM-L6-v2"
            )
        )

    except Exception:
        return HuggingFaceEmbeddings(
            model_name="intfloat/e5-small-v2"
        )


# ============================================================
# 6. INITIALIZE RESEARCH AGENT
# ============================================================

def initialize_agent(api_key):
    """
    Create a new ResearchAgent for each analysis.

    Embeddings are cached separately.
    This avoids sharing mutable research state
    across different analysis runs.
    """

    os.environ["GOOGLE_API_KEY"] = api_key

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        api_key=api_key
    )

    try:
        from bing_search import BingSearchTool

        search_tool = BingSearchTool(
            max_results=5
        )

        print("Web search tool initialized.")

    except Exception as exc:

        print(
            "Web search initialization failed:",
            exc
        )

        search_tool = None

    return ResearchAgent(
        llm=llm,
        embeddings_model=get_embeddings(),
        search_tool=search_tool
    )


# ============================================================
# 7. INITIALIZE EMPTY ANALYSIS RESULTS
# ============================================================

def empty_analysis(company_name, ticker):

    return {
        "company_name": company_name,

        "stock_ticker": ticker,

        "date": (
            datetime.datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        ),

        "status": "error",

        "error": False,

        "feedback": None,

        "detailed_feedback": None,

        "financial_data": None,

        "market_outlook": {
            "answer": "Analysis not available.",
            "sources": []
        },

        "value_analysis": {
            "answer": "Analysis not available.",
            "sources": []
        },

        "devils_advocate": {
            "answer": "Analysis not available.",
            "sources": []
        },

        "final_summary": "Analysis not available.",

        # Improvement 1
        "recent_events": {
            "events": [],
            "rejected": [],
            "warnings": []
        },

        # Improvement 2
        "evidence_audit": {}
    }


# ============================================================
# 8. RUN FULL ANALYSIS
# ============================================================

def run_full_analysis(
    company_name,
    stock_ticker,
    api_key
):

    result = empty_analysis(
        company_name,
        stock_ticker
    )

    try:

        with st.spinner(
            f"Running analysis for {company_name}..."
        ):

            agent = initialize_agent(api_key)

            # ============================================
            # IMPROVEMENT 1: RECENT MATERIAL EVENTS
            # ============================================

            print(
                "\n===== RECENT MATERIAL EVENTS ====="
            )

            try:

                events_report = collect_verified_events(
                    search_tool=agent.search_tool,
                    company_name=company_name,
                    ticker=stock_ticker,
                    days=30
                )

            except Exception as exc:

                print(
                    "Recent events check failed:",
                    exc
                )

                events_report = {
                    "events": [],
                    "rejected": [],
                    "warnings": [
                        f"Recent events check failed: {exc}"
                    ]
                }

            result["recent_events"] = events_report

            agent.recent_event_report = events_report

            print(
                "Accepted event articles:",
                len(
                    events_report.get("events", [])
                )
            )

            print(
                "Rejected official pages:",
                len(
                    events_report.get("rejected", [])
                )
            )

            # ============================================
            # GET FINANCIAL DATA
            # ============================================

            print(
                "\n===== COLLECTING FINANCIAL DATA ====="
            )

            financial_data = get_stock_info.run(
                stock_ticker
            )

            result["financial_data"] = financial_data

            if (
                not isinstance(financial_data, str)
                or financial_data.startswith("Error")
            ):

                st.warning(
                    "Financial data is incomplete. "
                    "Analysis will use available sources."
                )

            # ============================================
            # AGENT 1: MARKET INVESTOR
            # ============================================

            print(
                "\n===== MARKET INVESTOR ====="
            )

            result["market_outlook"] = (
                agent.generate_market_outlook(
                    company_name,
                    stock_ticker
                )
            )

            # ============================================
            # AGENT 2: VALUE INVESTOR
            # ============================================

            print(
                "\n===== VALUE INVESTOR ====="
            )

            result["value_analysis"] = (
                agent.generate_value_analysis(
                    company_name,
                    stock_ticker
                )
            )

            # ============================================
            # AGENT 3: DEVIL'S ADVOCATE
            # ============================================

            print(
                "\n===== DEVIL'S ADVOCATE ====="
            )

            result["devils_advocate"] = (
                agent.generate_devils_advocate_view(
                    company_name,
                    stock_ticker
                )
            )

            # ============================================
            # IMPROVEMENT 2: EVIDENCE AUDIT
            #
            # No additional Gemini API calls.
            # ============================================

            print(
                "\n===== EVIDENCE AUDIT ====="
            )

            result["evidence_audit"] = (
                audit_all_reports(
                    market_outlook=(
                        result["market_outlook"]
                    ),
                    value_analysis=(
                        result["value_analysis"]
                    ),
                    devils_advocate=(
                        result["devils_advocate"]
                    )
                )
            )

            for key, audit in (
                result["evidence_audit"].items()
            ):

                print(
                    audit.get("agent", key),
                    "| Statements:",
                    audit.get(
                        "total_statements", 0
                    ),
                    "| Sources:",
                    audit.get(
                        "total_sources", 0
                    ),
                    "| Counts:",
                    audit.get("counts", {})
                )

            # ============================================
            # AGENT 4: LEAD ANALYST
            #
            # Receives:
            # - Market Investor analysis
            # - Value Investor analysis
            # - Devil's Advocate analysis
            # - Recent events (via ResearchAgent)
            # - Evidence Audit
            # ============================================

            print(
                "\n===== LEAD ANALYST ====="
            )

            result["final_summary"] = (
                agent.generate_final_summary(
                    company_name,

                    result["market_outlook"].get(
                        "answer", ""
                    ),

                    result["value_analysis"].get(
                        "answer", ""
                    ),

                    result["devils_advocate"].get(
                        "answer", ""
                    ),

                    evidence_audit=(
                        result["evidence_audit"]
                    )
                )
            )

            result["status"] = "complete"

    except Exception as exc:

        result["error"] = True
        result["status"] = "error"

        result["error_message"] = str(exc)

        result["traceback"] = (
            traceback.format_exc()
        )

        print(
            "\n===== ANALYSIS ERROR ====="
        )

        print(
            result["traceback"]
        )

    return result


# ============================================================
# 9. DISPLAY RECENT MATERIAL EVENTS
# ============================================================

def display_recent_events(result):

    with st.expander(
        "📰 Recent Material Events",
        expanded=False
    ):

        st.caption(
            "Official-source articles passing "
            "preliminary date and content checks. "
            "Individual claims have not been "
            "independently verified."
        )

        report = result.get(
            "recent_events"
        ) or {}

        events = report.get(
            "events", []
        )

        rejected = report.get(
            "rejected", []
        )

        warnings = report.get(
            "warnings", []
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Articles for review",
            len(events)
        )

        col2.metric(
            "Rejected official pages",
            len(rejected)
        )

        # ----------------------------------------
        # Accepted articles
        # ----------------------------------------

        if not events:

            st.info(
                "No article passed the "
                "preliminary checks."
            )

        for index, event in enumerate(
            events, 1
        ):

            with st.container(border=True):

                st.markdown(
                    f"**{index}. "
                    f"{event.get('title', 'Untitled')}**"
                )

                st.write(
                    "Date:",
                    event.get(
                        "publication_date", "N/A"
                    )
                )

                st.write(
                    "Type:",
                    ", ".join(
                        event.get(
                            "event_types", []
                        )
                    )
                )

                st.write(
                    "Status:",
                    event.get(
                        "status", "N/A"
                    )
                )

                st.write(
                    "URL:",
                    event.get(
                        "url", ""
                    )
                )

                with st.expander(
                    "Extracted article text"
                ):

                    st.write(
                        event.get(
                            "content", ""
                        )
                    )

        # ----------------------------------------
        # Rejected sources
        # ----------------------------------------

        if rejected:

            st.markdown(
                "**Rejected official pages**"
            )

            for item in rejected:

                st.caption(
                    f"{item.get('url', '')}"
                    " — "
                    f"{item.get('reason', '')}"
                )

        # ----------------------------------------
        # Warnings
        # ----------------------------------------

        if warnings:

            st.markdown(
                "**Search / verification warnings**"
            )

            for warning in warnings:

                st.warning(
                    warning
                )


# ============================================================
# 10. DISPLAY EVIDENCE AUDIT
# ============================================================

def display_evidence_audit(result):

    with st.expander(
        "🔎 Evidence Audit",
        expanded=False
    ):

        st.caption(
            "Citation traceability check only. "
            "A traceable citation does not prove "
            "that its source supports the claim."
        )

        reports = result.get(
            "evidence_audit"
        ) or {}

        if not reports:

            st.info(
                "Evidence audit is unavailable "
                "for this report."
            )

            return

        for key, audit in reports.items():

            st.markdown(
                f"### {audit.get('agent', key)}"
            )

            counts = audit.get(
                "counts", {}
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Statements inspected",
                audit.get(
                    "total_statements", 0
                )
            )

            col2.metric(
                "Retrieved sources",
                audit.get(
                    "total_sources", 0
                )
            )

            col3.metric(
                "Invalid citations",
                counts.get(
                    "INVALID_CITATION", 0
                )
            )

            st.caption(
                f"No citation: "
                f"{counts.get('NO_CITATION', 0)}"
                " | "
                f"Snippet/mixed: "
                f"{counts.get('SNIPPET_ONLY_OR_MIXED', 0)}"
                " | "
                f"Extracted document: "
                f"{counts.get('DOCUMENT_CITED', 0)}"
            )

            # ----------------------------------------
            # Statement-level findings
            # ----------------------------------------

            for finding in audit.get(
                "findings", []
            ):

                with st.container(border=True):

                    st.write(
                        finding.get(
                            "statement", ""
                        )
                    )

                    st.caption(
                        f"{finding.get('status', '')}"
                        " — "
                        f"{finding.get('reason', '')}"
                    )

                    # --------------------------------
                    # Source details
                    # --------------------------------

                    for source in finding.get(
                        "matched_sources", []
                    ):

                        st.write(
                            f"[{source.get('citation_id', '?')}] "
                            f"{source.get('title', '')}"
                            " | "
                            f"{source.get('evidence_type', 'unknown')}"
                        )

                        st.write(
                            source.get(
                                "url", ""
                            )
                        )

                        with st.expander(
                            "Cited source excerpt"
                        ):

                            st.write(
                                source.get(
                                    "excerpt", ""
                                )
                            )

            # ----------------------------------------
            # Audit warnings
            # ----------------------------------------

            for warning in audit.get(
                "warnings", []
            ):

                st.warning(
                    warning
                )


# ============================================================
# 11. FEEDBACK
# ============================================================

def display_feedback(result):

    st.subheader(
        "Was this analysis helpful?"
    )

    key = result.get(
        "date", "unknown"
    )

    if result.get("error"):

        st.warning(
            "Feedback is disabled "
            "for failed analyses."
        )

        return

    if result.get("feedback") is not None:

        st.info(
            "Thank you for your feedback!"
        )

        if (
            result.get("feedback") == "downvoted"
            and not result.get("detailed_feedback")
        ):

            note = st.text_area(
                "What could be improved?",
                key=f"text_{key}"
            )

            if st.button(
                "Submit Detailed Feedback",
                key=f"submit_{key}"
            ):

                result["detailed_feedback"] = note

                st.rerun()

        return

    col1, col2, col3 = st.columns(
        [1, 1, 1]
    )

    if col1.button(
        "👍 Upvote",
        key=f"up_{key}",
        use_container_width=True
    ):

        result["feedback"] = "upvoted"

        st.rerun()

    if col2.button(
        "👎 Downvote",
        key=f"down_{key}",
        use_container_width=True
    ):

        result["feedback"] = "downvoted"

        st.rerun()

    if col3.button(
        "⚠️ Report Error",
        key=f"err_{key}",
        use_container_width=True
    ):

        result["feedback"] = "error"

        st.rerun()


# ============================================================
# 12. DISPLAY COMPLETE ANALYSIS
# ============================================================

def display_result(result):

    if result.get("status") == "pending":

        st.info(
            "Analysis pending..."
        )

        return

    if result.get("error"):

        st.error(
            "Analysis failed: "
            + result.get(
                "error_message",
                "Unknown error"
            )
        )

        with st.expander(
            "Technical details"
        ):

            st.code(
                result.get(
                    "traceback", ""
                )
            )

        return

    st.header(
        f"Analysis for {result['company_name']} "
        f"({result['stock_ticker'].upper()})",
        divider="rainbow"
    )

    # ============================================
    # FINANCIAL DATA
    # ============================================

    st.subheader(
        "Key Financial Data"
    )

    financials = parse_financial_data(
        result.get(
            "financial_data"
        )
    )

    if not financials:

        st.warning(
            "Financial data is currently "
            "unavailable for this stock."
        )

    else:

        price = first_number(
            financials,
            [
                "Current Price",
                "Previous Close"
            ]
        )

        pe = first_number(
            financials,
            ["Trailing P/E"]
        )

        eps = first_number(
            financials,
            ["Trailing EPS"]
        )

        cols = st.columns(4)

        cols[0].metric(
            "Current Price",
            (
                f"${price:,.2f}"
                if price is not None
                else "N/A"
            )
        )

        cols[1].metric(
            "Market Cap",
            format_large_number(
                financials.get(
                    "Market Cap"
                )
            )
        )

        cols[2].metric(
            "P/E Ratio",
            (
                f"{pe:.2f}"
                if pe is not None
                else "N/A"
            )
        )

        cols[3].metric(
            "EPS",
            (
                f"{eps:.2f}"
                if eps is not None
                else "N/A"
            )
        )

    # ============================================
    # AGENT ANALYSIS TABS
    # ============================================

    tabs = st.tabs([
        "Final Summary",
        "Market Outlook",
        "Value Analysis",
        "Devil's Advocate",
        "Feedback"
    ])

    with tabs[0]:

        display_analysis(
            "Final Consensus Summary",
            result["company_name"],
            result.get(
                "final_summary", ""
            ),
            is_summary=True
        )

    with tabs[1]:

        display_analysis(
            "AI-Generated Market Investor Outlook",
            result["company_name"],
            result.get(
                "market_outlook", {}
            )
        )

    with tabs[2]:

        display_analysis(
            "AI-Generated Value Investor Analysis",
            result["company_name"],
            result.get(
                "value_analysis", {}
            )
        )

    with tabs[3]:

        display_analysis(
            "AI-Generated Devil's Advocate View",
            result["company_name"],
            result.get(
                "devils_advocate", {}
            )
        )

    with tabs[4]:

        display_feedback(
            result
        )

    # ============================================
    # IMPROVEMENT 1 DISPLAY
    # ============================================

    display_recent_events(
        result
    )

    # ============================================
    # IMPROVEMENT 2 DISPLAY
    # ============================================

    display_evidence_audit(
        result
    )


# ============================================================
# 13. RUN BUTTON
# ============================================================

if run_button:

    if not google_api_key:

        st.error(
            "Please enter your Google Gemini API Key."
        )

    elif (
        not company_name_input.strip()
        or not stock_ticker_input.strip()
    ):

        st.error(
            "Please enter a company name "
            "and a stock ticker."
        )

    else:

        st.session_state.analysis_history.insert(
            0,
            {
                "company_name": (
                    company_name_input.strip()
                ),

                "stock_ticker": (
                    stock_ticker_input.strip().upper()
                ),

                "date": (
                    datetime.datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                ),

                "status": "pending"
            }
        )

        st.session_state.current_analysis_index = 0

        st.session_state["pending_api_key"] = (
            google_api_key
        )

        st.rerun()


# ============================================================
# 14. EXECUTE PENDING ANALYSIS
# ============================================================

pending_index = next(
    (
        i
        for i, item in enumerate(
            st.session_state.analysis_history
        )
        if item.get("status") == "pending"
    ),
    None
)

if pending_index is not None:

    pending = (
        st.session_state.analysis_history[
            pending_index
        ]
    )

    api_key = (
        st.session_state.get(
            "pending_api_key"
        )
        or google_api_key
    )

    if not api_key:

        st.error(
            "API key missing. "
            "Enter the key in the sidebar."
        )

        st.stop()

    finished = run_full_analysis(
        pending["company_name"],
        pending["stock_ticker"],
        api_key
    )

    st.session_state.analysis_history[
        pending_index
    ] = finished

    st.session_state.current_analysis_index = (
        pending_index
    )

    st.session_state.pop(
        "pending_api_key",
        None
    )

    st.rerun()


# ============================================================
# 15. SHOW CURRENT ANALYSIS
# ============================================================

current_index = (
    st.session_state.current_analysis_index
)

history = (
    st.session_state.analysis_history
)

if (
    current_index is not None
    and 0 <= current_index < len(history)
):

    display_result(
        history[current_index]
    )

else:

    st.info(
        "Run a new analysis using the sidebar."
    )


# ============================================================
# 16. ANALYSIS HISTORY
# ============================================================

st.header(
    "Analysis History",
    divider="gray"
)

if not history:

    st.info(
        "No previous analyses to display."
    )

else:

    for index, item in enumerate(history):

        with st.container(border=True):

            col1, col2, col3 = st.columns(
                [4, 2, 2]
            )

            col1.write(
                f"**{item.get('company_name', 'N/A')} "
                f"({item.get('stock_ticker', 'N/A')})**"
            )

            col1.caption(
                item.get(
                    "date", ""
                )
            )

            status = item.get(
                "status"
            )

            if status == "pending":

                col2.info(
                    "⏳ Pending..."
                )

            elif status == "error":

                col2.error(
                    "❌ Failed"
                )

            elif item.get("feedback") == "upvoted":

                col2.success(
                    "👍 Liked"
                )

            elif item.get("feedback") == "downvoted":

                col2.warning(
                    "👎 Disliked"
                )

            # ----------------------------------------
            # View previous analysis
            # ----------------------------------------

            if status in (
                "complete",
                "error"
            ):

                if col3.button(
                    "👁️ View",
                    key=f"view_{index}",
                    use_container_width=True
                ):

                    st.session_state.current_analysis_index = (
                        index
                    )

                    st.rerun()

            # ----------------------------------------
            # Delete previous analysis
            # ----------------------------------------

            if col3.button(
                "🗑️ Delete",
                key=f"del_{index}",
                use_container_width=True
            ):

                st.session_state.analysis_history.pop(
                    index
                )

                if (
                    st.session_state.current_analysis_index
                    == index
                ):

                    st.session_state.current_analysis_index = (
                        None
                    )

                elif (
                    st.session_state.current_analysis_index
                    is not None
                    and
                    st.session_state.current_analysis_index
                    > index
                ):

                    st.session_state.current_analysis_index -= 1

                st.rerun()


# ============================================================
# 17. DISCLAIMER
# ============================================================

st.divider()

st.info(
    "**Disclaimer:** This tool is for informational "
    "and educational purposes only and does not "
    "constitute financial advice."
)
