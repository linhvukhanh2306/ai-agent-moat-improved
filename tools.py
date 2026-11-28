import yfinance as yf
from langchain.tools import tool
import io
import ipaddress
import socket
from urllib.parse import urlparse, urljoin

import pymupdf as fitz
from bs4 import BeautifulSoup
import requests  # Keep for potential future use, but not for yfinance session


@tool
def get_stock_info(ticker: str) -> str:
    """Fetch financial metrics with independent Yahoo Finance fallbacks."""
    import yfinance as yf

    ticker = ticker.strip().upper()
    stock = yf.Ticker(ticker)

    data = {
        "Company Name": "N/A",
        "Symbol": ticker,
        "Current Price": "N/A",
        "Previous Close": "N/A",
        "Open": "N/A",
        "Day Low": "N/A",
        "Day High": "N/A",
        "Market Cap": "N/A",
        "Trailing P/E": "N/A",
        "Forward P/E": "N/A",
        "Trailing EPS": "N/A",
        "Volume": "N/A",
        "52 Week High": "N/A",
        "52 Week Low": "N/A",
    }

    errors = []

    # Step 1: Get recent closing prices.
    # Do not use fast_info because it can raise currentTradingPeriod.
    try:
        hist = stock.history(period="5d", auto_adjust=False)

        if not hist.empty:
            close = hist["Close"].dropna()

            if not close.empty:
                data["Current Price"] = float(close.iloc[-1])

                if len(close) >= 2:
                    data["Previous Close"] = float(close.iloc[-2])

            latest = hist.iloc[-1]

            for source, target in [
                ("Open", "Open"),
                ("Low", "Day Low"),
                ("High", "Day High"),
                ("Volume", "Volume"),
            ]:
                value = latest.get(source)
                if value is not None:
                    import pandas as pd
                    if pd.notna(value):
                        data[target] = float(value)

            print("Successfully retrieved recent AAPL price history." if ticker == "AAPL"
                  else f"Successfully retrieved price history for {ticker}.")
        else:
            errors.append("Price history returned no rows.")

    except Exception as e:
        errors.append(f"Price history failed: {e}")

    # Step 2: Retrieve valuation and company information separately.
    try:
        info = stock.get_info()

        mapping = {
            "Company Name": "longName",
            "Market Cap": "marketCap",
            "Trailing P/E": "trailingPE",
            "Forward P/E": "forwardPE",
            "Trailing EPS": "trailingEps",
            "52 Week High": "fiftyTwoWeekHigh",
            "52 Week Low": "fiftyTwoWeekLow",
        }

        for label, key in mapping.items():
            value = info.get(key)
            if value is not None:
                data[label] = value

        if data["Current Price"] == "N/A":
            value = info.get("regularMarketPrice")
            if value is not None:
                data["Current Price"] = value

        if data["Volume"] == "N/A":
            value = info.get("volume")
            if value is not None:
                data["Volume"] = value

        print(f"Retrieved company information for {ticker}.")

    except Exception as e:
        errors.append(f"Company information failed: {e}")

    # Step 3: Report missing data without inventing values.
    for error in errors:
        print(f"Yahoo Finance warning: {error}")

    if all(
        data[key] == "N/A"
        for key in ("Current Price", "Market Cap", "Trailing EPS")
    ):
        return (
            f"Error: Could not retrieve usable financial data for {ticker}. "
            + " | ".join(errors)
        )

    return "\n".join(
        f"{key}: {value}"
        for key, value in data.items()
    )

    """
    Fetches key financial information for a given stock ticker using the yfinance library.
    Uses a multi-step, resilient fallback approach and handles different key casings.
    Returns a formatted string of the data, using 'N/A' for unavailable metrics.
    """
    try:
        # --- FIX: Do not pass a session. Let yfinance handle it with curl_cffi. ---
        stock = yf.Ticker(ticker)

        data = {}
        fi = getattr(stock, "fast_info", {}) or {}

        # --- FIX: Helper function to gracefully handle snake_case and camelCase keys ---
        def pick(*keys):
            for k in keys:
                v = fi.get(k)
                if v is not None:
                    return v
            return None

        data["Current Price"]  = pick("last_price", "lastPrice")
        data["Previous Close"] = pick("previous_close", "previousClose")
        data["Open"]           = pick("open", "regularMarketOpen")
        data["Day Low"]        = pick("day_low", "dayLow")
        data["Day High"]       = pick("day_high", "dayHigh")
        data["Volume"]         = pick("last_volume", "volume")
        data["Market Cap"]     = pick("market_cap", "marketCap")

        # --- FIX: Broader, safer history fallback ---
        if data.get("Current Price") is None:
            try:
                hist = stock.history(period="5d")
                if not hist.empty:
                    close = hist["Close"].dropna()
                    if not close.empty:
                        data["Current Price"] = float(close.iloc[-1])
                    if data.get("Open") is None and "Open" in hist.columns:
                        opening = hist["Open"].dropna()
                        if not opening.empty:
                            data["Open"] = float(opening.iloc[-1])
                    if data.get("Previous Close") is None and len(close) > 1:
                        data["Previous Close"] = float(close.iloc[-2])
            except Exception:
                pass # Ignore history failure

        # Optional: keep get_info(), but never let it fail the run
        try:
            info = stock.get_info()
            data["Company Name"] = info.get('longName')
            data["Symbol"] = info.get('symbol')
            data["Trailing P/E"] = info.get('trailingPE')
            data["Forward P/E"] = info.get('forwardPE')
            data["Trailing EPS"] = info.get('trailingEps')
            data["52 Week High"] = info.get('fiftyTwoWeekHigh')
            data["52 Week Low"] = info.get('fiftyTwoWeekLow')
            if data.get("Market Cap") is None: data["Market Cap"] = info.get('marketCap')
            if data.get("Volume") is None: data["Volume"] = info.get('volume')
        except Exception:
            pass # get_info() is non-critical

        # --- FIX: Remove hard error gate. Proceed with N/A. ---
        if data.get("Current Price") is None:
            data["Current Price"] = "N/A" # Set to N/A instead of returning an error string

        key_order = [
            "Company Name", "Symbol", "Current Price", "Previous Close", "Open",
            "Day Low", "Day High", "Market Cap", "Trailing P/E", "Forward P/E",
            "Trailing EPS", "Volume", "52 Week High", "52 Week Low"
        ]
        
        report = []
        for key in key_order:
            value = data.get(key)
            report.append(f"{key}: {value if value is not None else 'N/A'}")

        return "\n".join(report)

    except Exception as e:
        return f"Error: An unexpected exception occurred while fetching data for ticker '{ticker}'. Details: {e}"


def _validate_public_url(url: str):
    """Allow only public HTTPS destinations."""
    parsed = urlparse(url)

    if parsed.scheme != "https":
        raise ValueError("Only HTTPS URLs are supported.")

    host = parsed.hostname

    if not host or host.lower() == "localhost":
        raise ValueError("Invalid website hostname.")

    # Reject private/local IP addresses and local DNS results.
    addresses = socket.getaddrinfo(
        host, 443, type=socket.SOCK_STREAM
    )

    if not addresses:
        raise ValueError("Hostname cannot be resolved.")

    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])

        if not ip.is_global:
            raise ValueError("Non-public address is blocked.")


@tool
def scrape_website(url: str) -> str:
    """
    Extract readable text from a public HTML or PDF URL.
    """
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 "
                "(compatible; AcademicFinancialResearch/1.0)"
            )
        }

        current_url = url
        response = None

        # Validate every redirect before requesting it.
        for _ in range(4):
            _validate_public_url(current_url)

            response = requests.get(
                current_url,
                headers=headers,
                timeout=(8, 20),
                stream=True,
                allow_redirects=False
            )

            if response.status_code in (301, 302, 303, 307, 308):
                location = response.headers.get("Location")
                response.close()

                if not location:
                    return "Error: Redirect has no destination."

                current_url = urljoin(current_url, location)
                continue

            break
        else:
            return "Error: Too many redirects."

        response.raise_for_status()

        # Limit downloads to 8 MB.
        max_bytes = 8 * 1024 * 1024
        content = bytearray()

        try:
            for chunk in response.iter_content(65536):
                if not chunk:
                    continue

                content.extend(chunk)

                if len(content) > max_bytes:
                    return "Error: Document exceeds 8 MB."
        finally:
            response.close()

        content_type = response.headers.get(
            "Content-Type", ""
        ).lower()

        is_pdf = (
            "application/pdf" in content_type
            or current_url.lower().split("?")[0].endswith(".pdf")
        )

        
        if is_pdf:
            with fitz.open(
                stream=io.BytesIO(content),
                filetype="pdf"
            ) as pdf:

                pages = []

                for page_number, page in enumerate(pdf, start=1):
                    page_text = page.get_text("text")

                    pages.append(
                        f"\n[PDF PAGE {page_number}]\n"
                        f"{page_text}"
                    )

                text = "\n".join(pages)

            max_chars = 120000

        elif (

            "text/html" in content_type
            or "application/xhtml+xml" in content_type
        ):
            soup = BeautifulSoup(
                bytes(content),
                "html.parser"
            )

            for tag in soup([
                "script", "style", "nav", "footer",
                "header", "noscript"
            ]):
                tag.decompose()

            main_content = (
                soup.find("main")
                or soup.find("article")
                or soup.body
                or soup
            )

            text = main_content.get_text(
                separator=" ",
                strip=True
            )
            max_chars = 20000

        else:
            return (
                "Error: Unsupported content type: "
                + content_type
            )

        text = " ".join(text.split())

        if len(text) < 100:
            return "Error: Not enough extractable text."

        return text[:max_chars]

    except Exception as e:
        return f"Error: Could not read document: {e}"
