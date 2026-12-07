import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent / ".env"


class LLMError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def load_env():
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if v.strip():
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()


def keys() -> dict:
    return {"gemini": os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "",
            "groq": os.getenv("GROQ_API_KEY") or ""}


def available() -> list[str]:
    return [p for p, k in keys().items() if k]


def detect_provider(key: str) -> str | None:
    key = key.strip()
    if key.startswith("AIza"):
        return "gemini"
    if key.startswith("gsk_"):
        return "groq"
    return None


def save_key(provider: str, key: str):
    name = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}[provider]
    os.environ[name] = key
    lines = ENV_FILE.read_text(encoding="utf-8").splitlines() if ENV_FILE.exists() else []
    lines = [l for l in lines if not l.startswith(name + "=")] + [f"{name}={key}"]
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _http(url: str, body=None, headers=None, timeout=40) -> dict:
    h = {"User-Agent": "Mozilla/5.0 EduRAG/1.0", "Content-Type": "application/json"}
    h.update(headers or {})
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", errors="replace")
        m = re.search(r'"message"\s*:\s*"([^"]+)"', msg)
        raise LLMError(e.code, (m.group(1) if m else msg)[:200])
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise LLMError(0, f"no network ({e})"[:120])


# ----------------------------------------------------------------------------- Gemini
GEMINI_PREFERRED = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash", "gemini-2.0-flash-lite"]
_gemini_models: list[str] | None = None
_last_good: dict[str, str] = {}      # remember the model that worked, try it first next time


def _gemini_candidates(key: str) -> list[str]:
    global _gemini_models
    if _gemini_models is None:
        try:
            data = _http("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
                         headers={"x-goog-api-key": key}, timeout=15)
            found = []
            for m in data.get("models", []):
                n = m["name"].replace("models/", "")
                if ("generateContent" in m.get("supportedGenerationMethods", []) and "flash" in n
                        and not re.search(r"image|tts|audio|live|embed|vision|robot|computer|exp", n)):
                    found.append(n)
            stable = sorted([n for n in found if "preview" not in n], reverse=True)
            pref = [n for n in GEMINI_PREFERRED if n in found]
            _gemini_models = (pref + [n for n in stable if n not in pref] +
                              [n for n in found if "preview" in n])[:6] or GEMINI_PREFERRED
        except LLMError as e:
            if e.status in (400, 401, 403):
                raise                      # bad key: tell the user, don't hide it
            return GEMINI_PREFERRED
    return _gemini_models


def _gemini(system: str, user: str, max_tokens: int, key: str) -> tuple[str, str]:
    errors = []
    cands = _gemini_candidates(key)
    if _last_good.get("gemini") in cands:
        cands = [_last_good["gemini"]] + [m for m in cands if m != _last_good["gemini"]]
    for model in cands[:4]:
        cfg = {"temperature": 0.2, "maxOutputTokens": max_tokens}
        if "2.5" in model and "pro" not in model:
            cfg["thinkingConfig"] = {"thinkingBudget": 0}      # no hidden "thinking" tokens
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": cfg}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for attempt in range(2):
            try:
                d = _http(url, body, {"x-goog-api-key": key})
                parts = (d.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts).strip()
                if text:
                    _last_good["gemini"] = model
                    return text, f"Gemini · {model}"
                errors.append(f"{model}: empty reply")
                break
            except LLMError as e:
                if e.status in (401, 403) or "API key" in str(e):
                    raise LLMError(e.status, f"key rejected ({e})")
                if e.status == 400 and "thinkingConfig" in body["generationConfig"] and attempt == 0:
                    body["generationConfig"].pop("thinkingConfig")
                    continue
                errors.append(f"{model}: {e.status or 'network'} {str(e)[:60]}")
                if e.status == 0:
                    raise LLMError(0, str(e))
                time.sleep(0.6)
                break
    raise LLMError(503, "; ".join(errors[-3:]) or "no model answered")


# ----------------------------------------------------------------------------- Groq
GROQ_MODELS = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]
_groq_models: list[str] | None = None


def _groq_candidates(key: str) -> list[str]:
    """Ask Groq which models this key can actually use (their catalogue changes)."""
    global _groq_models
    if _groq_models is None:
        try:
            d = _http("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=15)
            ids = [m["id"] for m in d.get("data", [])
                   if not re.search(r"whisper|guard|tts|orpheus|playai|compound|safeguard|embed|qwen", m["id"])]
            pref = [m for m in GROQ_MODELS if m in ids]
            _groq_models = (pref + [m for m in ids if m not in pref])[:4] or GROQ_MODELS
        except LLMError as e:
            if e.status in (401, 403):
                raise LLMError(e.status, f"key rejected ({e})")
            return GROQ_MODELS
    return _groq_models


def _groq(system: str, user: str, max_tokens: int, key: str) -> tuple[str, str]:
    errors = []
    cands = _groq_candidates(key)
    if _last_good.get("groq") in cands:
        cands = [_last_good["groq"]] + [m for m in cands if m != _last_good["groq"]]
    for model in cands:
        body = {"model": model, "temperature": 0.2, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if "gpt-oss" in model:                       # reasoning model: keep thinking short so it still answers
            body["reasoning_effort"] = "low"
            body["max_tokens"] = max(max_tokens, 1500)
        try:
            d = _http("https://api.groq.com/openai/v1/chat/completions", body,
                      {"Authorization": f"Bearer {key}"})
            text = (d["choices"][0]["message"].get("content") or "").strip()
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            if text:
                _last_good["groq"] = model
                return text, f"Groq · {model}"
            errors.append(f"{model}: empty reply")
        except LLMError as e:
            if e.status in (401, 403):
                raise LLMError(e.status, f"key rejected ({e})")
            if e.status == 0:
                raise
            errors.append(f"{model}: {e.status} {str(e)[:60]}")
    raise LLMError(503, "; ".join(errors[-3:]))


# ----------------------------------------------------------------------------- public API
def generate(system: str, user: str, max_tokens: int = 700, only: str | None = None) -> tuple[str, str]:
    """Returns (text, 'Provider · model'). Tries every provider that has a key."""
    k = keys()
    order = [p for p in ("gemini", "groq") if k[p] and (only in (None, p))]
    if not order:
        raise LLMError(0, "no API key set")
    problems = []
    for p in order:
        try:
            fn = _gemini if p == "gemini" else _groq
            return fn(system, user, max_tokens, k[p])
        except LLMError as e:
            problems.append(f"{p.title()}: {e}")
    raise LLMError(503, " | ".join(problems))


def test_key(key: str) -> tuple[str, str]:
    """Validate a pasted key with one tiny real call. Returns (provider, model_label)."""
    p = detect_provider(key)
    if p is None:
        if key.strip().startswith("xai-"):
            raise LLMError(0, "That's an xAI (Grok) key, which isn't free. Use a free Gemini (starts AIza) "
                              "or Groq (starts gsk_) key.")
        raise LLMError(0, "Key not recognised. Gemini keys start with AIza, Groq keys start with gsk_.")
    fn = _gemini if p == "gemini" else _groq
    global _gemini_models, _groq_models
    _gemini_models = _groq_models = None
    _, label = fn("Reply with the single word: ok", "ping", 20, key.strip())
    return p, label