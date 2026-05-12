"""
agent/tools.py — EduAgent v3
Internal tool  : keyword extractor (pure Python, no extra deps)
External tool 1: Wikipedia search (French first, English fallback)
External tool 2: Open Library book search (openlibrary.org REST API)
"""
import re
from collections import Counter

import requests
import wikipedia
from langchain.tools import Tool

# ── Stop-words (FR + EN) ─────────────────────────────────────────────────────
_STOP = {
    # French
    "le","la","les","de","du","des","un","une","et","en","au","aux","est",
    "sont","que","qui","dans","par","sur","pour","avec","il","elle","nous",
    "vous","ils","elles","ce","se","sa","son","ses","je","tu","mon","ma",
    "mes","ton","ta","tes","leur","leurs","plus","très","aussi","mais","ou",
    "où","si","ne","pas","tout","bien","comme","dont","car","donc","or",
    # English
    "the","a","an","is","are","of","to","in","it","be","was","this","that",
    "have","has","for","on","with","by","from","at","as","not","but","its",
    "their","they","we","you","he","she","can","will","do","did","been",
    "which","who","how","what","when","where","why","than","then","there",
}


# ── Internal Tool: Keyword Extractor ─────────────────────────────────────────
def extract_keywords(text: str, top_n: int = 8) -> list[str]:
    """
    Internal tool — extract the most frequent meaningful keywords from text.
    Uses TF-style frequency counting with stop-word filtering.
    No external dependencies required.
    """
    # Tokenise: lowercase, keep alphabetic tokens >= 3 chars (incl. accented)
    tokens = re.findall(r"\b[a-zA-ZÀ-ÿ]{3,}\b", text.lower())
    filtered = [t for t in tokens if t not in _STOP]
    freq = Counter(filtered)
    return [word for word, _ in freq.most_common(top_n)]


# ── External Tool: Wikipedia Search ──────────────────────────────────────────
def search_wikipedia(query: str, sentences: int = 5) -> dict:
    """
    External tool — search Wikipedia in French first, then English fallback.

    Returns
    -------
    dict with keys:
        found   : bool
        title   : str
        summary : str
        url     : str
        lang    : "fr" | "en" | ""
    """
    for lang in ("fr", "en"):
        try:
            wikipedia.set_lang(lang)
            results = wikipedia.search(query, results=3)
            if not results:
                continue
            # Attempt the top result
            try:
                summary = wikipedia.summary(
                    results[0], sentences=sentences, auto_suggest=False
                )
                page = wikipedia.page(results[0], auto_suggest=False)
                return {
                    "found": True,
                    "title": page.title,
                    "summary": summary,
                    "url": page.url,
                    "lang": lang,
                }
            except wikipedia.exceptions.DisambiguationError as dis:
                # Use first disambiguation option
                if not dis.options:
                    continue
                summary = wikipedia.summary(
                    dis.options[0], sentences=sentences, auto_suggest=False
                )
                page = wikipedia.page(dis.options[0], auto_suggest=False)
                return {
                    "found": True,
                    "title": page.title,
                    "summary": summary,
                    "url": page.url,
                    "lang": lang,
                }
        except Exception:
            continue   # try next language

    return {"found": False, "title": "", "summary": "", "url": "", "lang": ""}


# ── External Tool 2: Open Library Book Search ─────────────────────────────────
_OL_BASE_URL = "https://openlibrary.org/search.json"
_OL_FIELDS   = "title,author_name,first_publish_year,subject,isbn"


def search_openlibrary(query: str, limit: int = 3) -> str:
    """
    External tool — search Open Library (openlibrary.org) for books and
    academic resources matching the query.

    Parameters
    ----------
    query : search string (title, author, topic, ISBN, …)
    limit : number of books to return (default 3)

    Returns
    -------
    Formatted string with book details, or an error/empty message.
    """
    url = (
        f"{_OL_BASE_URL}"
        f"?q={requests.utils.quote(query)}"
        f"&limit={limit}"
        f"&fields={_OL_FIELDS}"
    )
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        docs = data.get("docs", [])

        if not docs:
            return "No books found for this query on Open Library."

        results = []
        for book in docs:
            title   = book.get("title", "Unknown title")
            authors = ", ".join(book.get("author_name", ["Unknown author"]))
            year    = book.get("first_publish_year", "N/A")
            # Limit subjects to avoid overly long strings
            subjects = ", ".join(book.get("subject", [])[:3])
            results.append(
                f"📖 **{title}**\n"
                f"   ✍️ {authors}\n"
                f"   📅 {year}\n"
                f"   🏷️ {subjects or 'N/A'}"
            )

        return "\n\n".join(results)

    except requests.exceptions.Timeout:
        # API took longer than 10 s — return graceful fallback
        return "Error: Open Library API request timed out (>10 s)."
    except requests.exceptions.RequestException as exc:
        # Network error, bad status, etc.
        return f"Error fetching from Open Library: {exc}"
    except Exception as exc:
        # Catch-all so the agent never crashes
        return f"Unexpected error querying Open Library: {exc}"


# LangChain Tool wrapper — can be added to any LangChain agent tools list
openlibrary_tool = Tool(
    name="Open Library Search",
    func=search_openlibrary,
    description=(
        "Search books and academic resources from Open Library. "
        "Use this tool when the user asks for book recommendations, "
        "wants references on an academic topic, or requests books by a specific author. "
        "Input should be a plain search string (title, author, topic, or ISBN)."
    ),
)
