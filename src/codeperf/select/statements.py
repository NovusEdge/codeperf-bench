from bs4 import BeautifulSoup


def has_english_section(html: str) -> bool:
    return BeautifulSoup(html, "html.parser").select_one("span.lang-en") is not None


def statement_text(html: str) -> str:
    """Plain text of a problem page; only the English section when the page has several languages."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    english = soup.select("span.lang-en")
    parts = english or [soup]
    return "\n".join(p.get_text("\n", strip=True) for p in parts)
