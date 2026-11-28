
import re
import json
import requests

from bs4 import BeautifulSoup
from urllib.parse import urlparse
from datetime import datetime


# Danh sách nguồn chính thức dùng để thử nghiệm
OFFICIAL_DOMAINS = {
    "investor.nvidia.com",
    "nvidianews.nvidia.com",
    "www.sec.gov",
    "sec.gov",
}


def extract_date(soup):
    """
    Tìm ngày công bố trong metadata của bài báo.
    Không lấy ngày ngẫu nhiên từ nội dung trang.
    """

    meta_names = [
        "article:published_time",
        "datePublished",
        "date",
        "pubdate",
        "publish-date",
        "publication_date",
    ]

    for name in meta_names:

        tag = (
            soup.find("meta", property=name)
            or soup.find("meta", attrs={"name": name})
            or soup.find("meta", attrs={"itemprop": name})
        )

        if tag:
            value = tag.get("content", "").strip()

            if value:
                return value

    # HTML time element
    time_tag = soup.find("time", datetime=True)

    if time_tag:
        return time_tag.get("datetime", "")

    # JSON-LD structured data
    for script in soup.find_all(
        "script",
        type="application/ld+json"
    ):

        try:
            data = json.loads(script.string or "{}")

            def find_date(obj):
                if isinstance(obj, dict):

                    if obj.get("datePublished"):
                        return obj["datePublished"]

                    for value in obj.values():
                        result = find_date(value)

                        if result:
                            return result

                elif isinstance(obj, list):

                    for item in obj:
                        result = find_date(item)

                        if result:
                            return result

                return None

            result = find_date(data)

            if result:
                return str(result)

        except (ValueError, TypeError):
            continue

    return None


def extract_date_from_article(text):
    """
    Tìm ngày trong phần đầu của bài viết.

    Chỉ sử dụng khi không tìm được metadata.
    Ngày lấy từ nội dung vẫn cần kiểm tra
    có đúng là ngày công bố hay không.
    """

    if not text:
        return None

    # Chỉ kiểm tra phần đầu bài để hạn chế
    # lấy nhầm ngày của các sự kiện được nhắc đến.
    beginning = text[:700]

    pattern = (
        r"\b(?:January|February|March|April|May|June|"
        r"July|August|September|October|November|December)"
        r"\s+\d{1,2},\s+\d{4}\b"
    )

    match = re.search(
        pattern,
        beginning,
        flags=re.IGNORECASE
    )

    if not match:
        return None

    try:
        parsed = datetime.strptime(
            match.group(),
            "%B %d, %Y"
        )

        return parsed.date().isoformat()

    except ValueError:
        return None

def normalize_publication_date(value):
    """
    Chuyển ngày metadata thành YYYY-MM-DD.
    """

    if not value:
        return None

    value = str(value).strip()

    match = re.search(
        r"\d{4}-\d{2}-\d{2}",
        value
    )

    if not match:
        return None

    try:
        return datetime.strptime(
            match.group(),
            "%Y-%m-%d"
        ).date().isoformat()

    except ValueError:
        return None


def verify_event_page(url):
    """
    Tải bài viết từ nguồn chính thức.

    SOURCE_READ:
        Tải được trang và trích xuất nội dung.

    SOURCE_DATE_CHECKED:
        Đọc được trang và ngày trong metadata.

    NOT_VERIFIED:
        Không đủ thông tin hoặc không truy cập được.

    Lưu ý: Đây chưa phải kiểm chứng
    tính đúng đắn của toàn bộ sự kiện.
    """

    result = {
        "url": url,
        "title": "",
        "publication_date": None,
        "content_excerpt": "",
        "status": "NOT_VERIFIED",
        "reason": "",
    }

    parsed = urlparse(url)

    if (
        parsed.scheme != "https"
        or parsed.hostname not in OFFICIAL_DOMAINS
    ):
        result["reason"] = (
            "Domain not in the official-source allowlist."
        )
        return result

    try:
        response = requests.get(
            url,
            timeout=20,
            allow_redirects=False,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 "
                    "FinancialResearchDemo/1.0"
                )
            }
        )

        if response.status_code != 200:
            result["reason"] = (
                f"HTTP status {response.status_code}"
            )
            return result

        if "text/html" not in response.headers.get(
            "Content-Type", ""
        ).lower():
            result["reason"] = "Response is not HTML."
            return result

        # Giới hạn kích thước nội dung xử lý
        if len(response.content) > 5_000_000:
            result["reason"] = "Page exceeds size limit."
            return result

        soup = BeautifulSoup(
            response.content,
            "html.parser"
        )

        title_tag = (
            soup.find("h1")
            or soup.find("title")
        )

        if title_tag:
            result["title"] = (
                title_tag.get_text(" ", strip=True)
            )



        for tag in soup([
            "script", "style", "nav",
            "footer", "header"
        ]):
            tag.decompose()

        main = (
            soup.find("article")
            or soup.find("main")
            or soup.body
            or soup
        )

        text = main.get_text(" ", strip=True)

        
        text = re.sub(r"\s+", " ", text)

        result["content_excerpt"] = text[:5000]

        # Ưu tiên ngày từ metadata.
        metadata_date = extract_date(soup)

        result["publication_date"] = (
            normalize_publication_date(metadata_date)
        )

        # Nếu metadata không có ngày,
        # thử tìm ngày ở phần đầu bài viết.
        if not result["publication_date"]:

            result["publication_date"] = (
                extract_date_from_article(text)
            )


        if len(text) < 150:
            result["reason"] = (
                "Page contains too little readable text."
            )
            return result

        result["status"] = "SOURCE_READ"

        if result["publication_date"]:
            result["status"] = "SOURCE_DATE_CHECKED"

        else:
            result["reason"] = (
                "Article text available, "
                "but publication date is missing."
            )

        return result

    except requests.RequestException as error:
        result["reason"] = (
            f"Request failed: {type(error).__name__}"
        )
        return result


if __name__ == "__main__":

    urls = [
        (
            "https://investor.nvidia.com/"
            "news/press-release-details/2026/"
            "NVIDIA-Announces-CEO-Transition/default.aspx"
        ),

        (
            "https://nvidianews.nvidia.com/news/"
            "nvidia-announces-financial-results-"
            "for-third-quarter-fiscal-2027"
        ),
    ]

    for url in urls:

        print("\n" + "=" * 65)

        print("CHECKING:", url)

        result = verify_event_page(url)

        print("STATUS:", result["status"])

        print("TITLE:", result["title"])

        print(
            "PUBLICATION DATE:",
            result["publication_date"]
        )

        print("REASON:", result["reason"])

        print(
            "CONTENT:",
            result["content_excerpt"][:900]
        )
