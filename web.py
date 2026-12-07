import json
import re
import urllib.parse
import urllib.request
from datetime import date

from rag import split_sentences


def _topic(q: str) -> str:
    q = q.strip().rstrip("?.! ")
    q = re.sub(r"^(what|who)('s| is| are| was| were)?\s+(an?\s+|the\s+)?", "", q, flags=re.I)
    q = re.sub(r"^(define|explain|describe|tell me about|meaning of)\s+(an?\s+|the\s+)?", "", q, flags=re.I)
    return q or q


def _search(query: str) -> dict | None:
    params = urllib.parse.urlencode({
        "action": "query", "format": "json", "generator": "search", "gsrsearch": query, "gsrlimit": 3,
        "prop": "extracts|info", "exintro": 1, "explaintext": 1, "exlimit": 3, "inprop": "url"})
    req = urllib.request.Request("https://en.wikipedia.org/w/api.php?" + params,
                                 headers={"User-Agent": "EduRAG/1.0 (student project)"})
    with urllib.request.urlopen(req, timeout=8) as r:
        data = json.loads(r.read().decode("utf-8", errors="replace"))
    pages = sorted((data.get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 99))
    for p in pages:
        ex = (p.get("extract") or "").strip()
        if len(ex) > 80 and "may refer to" not in ex[:200]:
            return {"title": p["title"], "url": p.get("fullurl"), "extract": ex[:1800]}
    return None


def lookup(question: str) -> dict | None:
    for q in dict.fromkeys([_topic(question), question]):
        try:
            hit = _search(q)
        except Exception:
            return None            
        if hit:
            hit.update(site="Wikipedia", retrieved=date.today().isoformat())
            return hit
    return None


def plain_summary(extract: str, n: int = 3) -> str:
    return " ".join(split_sentences(extract)[:n]) or extract[:400]
