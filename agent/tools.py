"""
agent/tools.py — EduAgent v3
Internal tool  : keyword extractor (pure Python, no extra deps)
External tool  : Wikipedia search (French first, English fallback)
"""
import re
from collections import Counter
import wikipedia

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
