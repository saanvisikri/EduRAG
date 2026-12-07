import hashlib
import io
import math
import os
import pickle
import re
import threading
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
CACHE = BASE / ".cache"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # it is 90 MB, downloadeded once
SEM_THRESHOLD = float(os.getenv("SEM_THRESHOLD", "0.30"))  
BM25_THRESHOLD = float(os.getenv("BM25_THRESHOLD", "2.5"))  

def load_pages(name: str, raw: bytes) -> list[tuple[int | None, str]]:
    low = name.lower()
    if low.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        return [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    if low.endswith(".docx"):
        import docx
        d = docx.Document(io.BytesIO(raw))
        return [(None, "\n".join(p.text for p in d.paragraphs))]
    if low.endswith(".txt") or low.endswith(".md"):
        return [(None, raw.decode("utf-8", errors="replace"))]
    raise ValueError(f"Unsupported file type: {name} (use PDF, DOCX or TXT)")


#chunking part of code
HEADING = re.compile(
    r"^(chapter|unit|section|module|part|lesson|topic)\b.{0,80}$|^\d+(\.\d+)*[.)]?\s+[A-Z][^.!?]{2,70}$", re.I)


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    return [s.strip() for s in parts if len(s.strip()) > 15]


def chunk_pages(pages, source: str, target_words: int = 110) -> list[dict]:
    """Group whole sentences into ~110-word passages (1 sentence overlap)."""
    units = []                     
    heading = ""
    for page, text in pages:
        para: list[str] = []

        def flush():
            if para:
                for s in split_sentences(" ".join(para)):
                    units.append((s, page, heading))
                para.clear()

        for line in text.splitlines():
            line = line.strip()
            if not line:
                flush()
            elif len(line) < 90 and not line.endswith((".", ",", ";")) and HEADING.match(line):
                flush()
                heading = line
            else:
                para.append(line)
        flush()

    chunks, cur, words = [], [], 0

    def emit():
        if cur:
            chunks.append({"text": " ".join(u[0] for u in cur), "source": source,
                           "page": cur[0][1], "heading": cur[0][2]})

    for u in units:
        if cur and (words >= target_words or u[2] != cur[-1][2]):
            emit()
            cur = [cur[-1]] if u[2] == cur[-1][2] else []
            words = sum(len(x[0].split()) for x in cur)
        cur.append(u)
        words += len(u[0].split())
    emit()
    return chunks


_model = None
_model_error = None
_model_lock = threading.Lock()
_vec_cache: dict[str, np.ndarray] = {}
try:
    _vec_cache = pickle.loads((CACHE / "emb.pkl").read_bytes())
except Exception:
    pass


def get_model():
    """Load the local embedding model once. Returns None if it can't be loaded."""
    global _model, _model_error
    with _model_lock:
        if _model is not None or _model_error:
            return _model
        try:
            from fastembed import TextEmbedding
            _model = TextEmbedding(EMBED_MODEL, cache_dir=str(CACHE / "models"))
        except Exception as e:  # no internet on first run, package missing...
            _model_error = f"{type(e).__name__}: {e}"[:200]
        return _model


def embedding_status() -> dict:
    return {"ready": _model is not None, "error": _model_error}


def embed_texts(texts: list[str]) -> np.ndarray | None:
    model = get_model()
    if model is None:
        return None
    out = np.array(list(model.embed(texts)), dtype=np.float32)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def embed_cached(texts: list[str]) -> np.ndarray | None:
    keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
    missing = [i for i, k in enumerate(keys) if k not in _vec_cache]
    if missing:
        vecs = embed_texts([texts[i] for i in missing])
        if vecs is None:
            return None
        for i, v in zip(missing, vecs):
            _vec_cache[keys[i]] = v
        try:
            CACHE.mkdir(exist_ok=True)
            (CACHE / "emb.pkl").write_bytes(pickle.dumps(_vec_cache))
        except OSError:
            pass
    return np.array([_vec_cache[k] for k in keys]) if keys else np.zeros((0, 384), np.float32)



STOP = set("a an the and or of to in on for with is are was were be been it this that these those as at by from "
           "what which who how why when where does do did can could should would about into than then its "
           "their there not no me tell explain define describe".split())


def stem(w: str) -> str:
    for suf in ("ingly", "edly", "ing", "ed", "es", "s", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def tokens(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    def __init__(self, docs: list[list[str]], k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = self.len.mean() if len(docs) else 1.0
        self.df = Counter(t for d in docs for t in set(d))
        self.n = len(docs)

    def scores(self, q: list[str]) -> np.ndarray:
        s = np.zeros(self.n)
        for t in set(q):
            if t not in self.df:
                continue
            idf = math.log(1 + (self.n - self.df[t] + 0.5) / (self.df[t] + 0.5))
            for i, tf in enumerate(self.tf):
                f = tf.get(t, 0)
                if f:
                    s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s



class Index:
    def __init__(self):
        self.docs: dict[str, list] = {}      
        self.chunks: list[dict] = []
        self.emb = None
        self.bm25 = None
        self.lock = threading.RLock()

    def add(self, name: str, raw: bytes) -> int:
        pages = load_pages(name, raw)
        new = chunk_pages(pages, name)
        if not new:
            raise ValueError(f"No readable text found in {name} (scanned PDFs need OCR).")
        with self.lock:
            self.docs[name] = pages
            self.chunks = [c for c in self.chunks if c["source"] != name] + new
            self._rebuild()
        return len(new)

    def remove(self, name: str):
        with self.lock:
            self.docs.pop(name, None)
            self.chunks = [c for c in self.chunks if c["source"] != name]
            self._rebuild()

    def clear(self):
        with self.lock:
            self.docs.clear()
            self.chunks = []
            self._rebuild()

    def _rebuild(self):
        texts = [c["text"] for c in self.chunks]
        self.emb = embed_cached(texts) if texts else None
        self.bm25 = BM25([tokens(t) for t in texts]) if texts else None

    def search(self, query: str, k: int = 4):
        """Returns (results, best_semantic_cosine | None, best_bm25)."""
        with self.lock:
            bm = self.bm25.scores(tokens(query))
            sem = None
            if self.emb is not None:
                qv = embed_texts([query])
                if qv is not None:
                    sem = self.emb @ qv[0]
            fused = defaultdict(float)
            for scores in (sem, bm):
                if scores is None or scores.max() <= 0:
                    continue
                for rank, i in enumerate(np.argsort(-scores)[:50]):
                    fused[int(i)] += 1.0 / (60 + rank + 1)     # Reciprocal Rank Fusion
            order = sorted(fused, key=fused.get, reverse=True)[:k]
            results = []
            for i in order:
                c = dict(self.chunks[i])
                c["semantic"] = float(sem[i]) if sem is not None else None
                c["keyword"] = float(bm[i])
                results.append(c)
            return results, (float(sem.max()) if sem is not None else None), float(bm.max())

    @staticmethod
    def is_strong(best_sem, best_bm) -> bool:
        if best_sem is not None:
            return best_sem >= SEM_THRESHOLD
        return best_bm >= BM25_THRESHOLD

    def text_for(self, source: str | None, max_chars: int = 12000) -> str:
        """Text to summarise: whole doc if small, else the most 'central' passages in reading order."""
        with self.lock:
            idx = [i for i, c in enumerate(self.chunks) if source in (None, "__all__", c["source"])]
            if not idx:
                return ""
            if sum(len(self.chunks[i]["text"]) for i in idx) > max_chars:
                if self.emb is not None:
                    sub = self.emb[idx]
                    centre = sub.mean(axis=0)
                    ranked = [idx[j] for j in np.argsort(-(sub @ centre))]
                else:
                    ranked = idx[:: max(1, len(idx) // 40)]
                keep, total = [], 0
                for i in ranked:
                    if total + len(self.chunks[i]["text"]) > max_chars:
                        break
                    keep.append(i)
                    total += len(self.chunks[i]["text"])
                idx = sorted(keep)
            return "\n\n".join(self.chunks[i]["text"] for i in idx)


# offline answering using the extractiev mode
def extractive_answer(query: str, results: list[dict], max_words: int = 75):
    """No AI needed: pick the 1-3 sentences (from the top passages) closest in meaning to the question."""
    cands, seen = [], set()                       
    for ri, r in enumerate(results[:2]):
        for s in split_sentences(r["text"]):
            if s not in seen:
                seen.add(s)
                cands.append((s, ri))
    if not cands:
        return results[0]["text"][:400], [0]
    sents = [c[0] for c in cands]
    qv = embed_texts([query])
    sv = embed_texts(sents) if qv is not None else None
    if sv is not None:
        scores = sv @ qv[0]
    else:
        q = set(tokens(query))
        scores = np.array([len(q & set(tokens(s))) / (len(q) or 1) for s in sents])
    m = re.match(r"\s*(?:what\s+(?:is|are)|define|meaning of)\s+(?:an?\s+|the\s+)?(.+?)\s*\??$", query, re.I)
    if m:
        pat = re.compile(r"\b" + re.escape(m.group(1).lower()) + r"s?\b.{0,25}\b(is|are|refers|means|can be defined)\b", re.I)
        scores = scores + np.array([0.25 if pat.search(s[:150]) else 0.0 for s in sents])
    best = int(np.argmax(scores))
    chosen = [best]
    for j in np.argsort(-scores):
        j = int(j)
        if j != best and scores[j] >= 0.75 * scores[best] and \
                sum(len(sents[x].split()) for x in chosen) + len(sents[j].split()) <= max_words:
            chosen.append(j)
        if len(chosen) == 3:
            break
    chosen.sort()
    return " ".join(sents[j] for j in chosen), sorted({cands[j][1] for j in chosen})
