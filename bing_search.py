
import os
from urllib.parse import urlparse
from ddgs import DDGS


class BingSearchTool:
    """
    Web search tool using DDGS.
    Keeps the old class name for compatibility with app.py.
    """

    def __init__(self, max_results=5):
        self.max_results = max_results

    def search_results(self, query):
        """
        Return a list of structured search results.
        Each item represents one real webpage.
        """
        try:
            ca_file = os.environ.get(
                "SSL_CERT_FILE",
                r"C:\certs\cacert.pem"
            )

            verify = (
                ca_file
                if os.path.isfile(ca_file)
                else True
            )

            with DDGS(
                timeout=20,
                verify=verify
            ) as search:

                raw_results = search.text(
                    query,
                    backend="google",
                    region="us-en",
                    max_results=self.max_results
                )

        except Exception as e:
            print(f"Web search failed: {e}")
            return []

        documents = []
        seen_urls = set()

        for result in raw_results or []:
            title = str(result.get("title", "")).strip()
            url = str(result.get("href", "")).strip()
            snippet = str(result.get("body", "")).strip()

            parsed = urlparse(url)
            domain = (parsed.hostname or "").lower()

            # Skip invalid, duplicate and advertising URLs.
            if parsed.scheme != "https":
                continue

            if not domain or url in seen_urls:
                continue

            if "bing.com/aclick" in url.lower():
                continue

            if not title or not snippet:
                continue

            seen_urls.add(url)

            documents.append({
                "title": title,
                "url": url,
                "snippet": snippet,
                "publisher": domain,
                "published": "Not verified"
            })

            if len(documents) >= self.max_results:
                break

        return documents

    def run(self, query):
        """
        Keep compatibility with code that calls
        search_tool.run(query).
        """
        results = self.search_results(query)

        if not results:
            return "SEARCH_UNAVAILABLE: No usable results."

        output = []

        for item in results:
            output.append(
                f"Title: {item['title']}\n"
                f"URL: {item['url']}\n"
                f"Publisher: {item['publisher']}\n"
                f"Publication date: {item['published']}\n"
                f"Content snippet: {item['snippet']}"
            )

        return "\n\n---\n\n".join(output)
