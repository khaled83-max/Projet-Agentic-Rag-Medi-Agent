"""
agent/tools.py — MediAgent
Internal tool 1: keyword extractor
Internal tool 2: medical disclaimer generator
External tool 1: Wikipedia search
External tool 2: Open Library book search
External tool 3: ArXiv search (medical papers)
"""
import re
from collections import Counter

import requests
import wikipedia
from langchain_core.tools import Tool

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


# ── Internal Tool 2: Medical Disclaimer ──────────────────────────────────────
def generate_disclaimer(topic: str) -> str:
    """
    Internal tool — generate a medical disclaimer for a given topic.
    """
    return (
        f"⚠️ Avertissement médical : Les informations fournies concernant '{topic}' "
        f"sont à but éducatif uniquement et ne constituent pas un avis médical. "
        f"Consultez toujours un professionnel de santé qualifié pour tout diagnostic et traitement."
    )

disclaimer_tool = Tool(
    name="Medical Disclaimer",
    func=generate_disclaimer,
    description=(
        "Always call this tool after answering any question about symptoms, "
        "treatments, medications, or diagnoses. Input is the medical topic discussed."
    )
)

# ── External Tool 1: Wikipedia Search ────────────────────────────────────────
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
        "Search Open Library for medical textbooks and clinical references. "
        "Use when the user asks for book recommendations on a medical topic."
    ),
)


# ── External Tool 3: ArXiv Search ─────────────────────────────────────────────
def search_arxiv(query: str) -> str:
    """
    External tool — search ArXiv for academic papers.
    
    Parameters
    ----------
    query : search string
    
    Returns
    -------
    Formatted string with paper details, or an error/empty message.
    """
    url = f"https://export.arxiv.org/api/query?search_query=all:{requests.utils.quote(query)}&max_results=3"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        
        import xml.etree.ElementTree as ET
        root = ET.fromstring(response.content)
        ns = {'atom': 'http://www.w3.org/2005/Atom'}
        
        results = []
        for entry in root.findall('atom:entry', ns):
            title = entry.find('atom:title', ns)
            title_text = title.text.strip().replace('\n', ' ') if title is not None else "Unknown Title"
            
            summary = entry.find('atom:summary', ns)
            summary_text = summary.text.strip().replace('\n', ' ')[:300] if summary is not None else "No summary available."
            
            authors = []
            for author in entry.findall('atom:author', ns):
                name = author.find('atom:name', ns)
                if name is not None and name.text:
                    authors.append(name.text.strip())
            authors_str = ", ".join(authors) if authors else "Unknown Authors"
            
            results.append(
                f"📄 **{title_text}**\n"
                f"   👥 {authors_str}\n"
                f"   📝 {summary_text}..."
            )
            
        return "\n\n".join(results) if results else "No papers found for this query on arXiv."
        
    except requests.exceptions.Timeout:
        return "Error: ArXiv API request timed out (>10 s)."
    except requests.exceptions.RequestException as exc:
        return f"Error fetching from ArXiv: {exc}"
    except Exception as exc:
        return f"Unexpected error querying ArXiv: {exc}"

arxiv_tool = Tool(
    name="ArXiv Search",
    func=search_arxiv,
    description=(
        "Search academic medical papers on arXiv. "
        "Use this tool for scientific medical questions, or when the user specifically asks for research papers. "
        "Input should be a plain search string."
    )
)
