import json, os, re, time
import requests
from config import LLM_PROVIDER, LLM_MODEL


def _check(r):
    if r.status_code >= 400:
        raise RuntimeError(f"LLM error {r.status_code}: {r.text[:300]}")
    return r


BUSY = (429, 500, 503, 504)
FALLBACK_MODELS = ["gemini-3.5-flash-lite"]   # used when the main model is busy or retired


def _post_retry(url, **kw):
    """Retries while Google is busy (503/429), up to about 10 minutes, then tries the backup model."""
    last = None
    for model_url in [url] + [url.replace(LLM_MODEL, m) for m in FALLBACK_MODELS if LLM_MODEL in url]:
        for attempt in range(12):
            try:
                r = requests.post(model_url, **kw)
            except requests.RequestException as e:          # timeouts and dropped connections
                last = e
                print(f"[llm] connection problem, retrying: {str(e)[:100]}", flush=True)
                time.sleep(min(15 * (attempt + 1), 120))
                continue
            if r.status_code not in BUSY and r.status_code != 404:
                return _check(r)
            last = r
            print(f"[llm] busy or unavailable ({r.status_code}), waiting and retrying...", flush=True)
            time.sleep(min(15 * (attempt + 1), 120))
        if model_url != url:
            break
    if isinstance(last, Exception):
        raise last
    return _check(last)


def ask(messages, system=""):
    """messages: [{'role': 'user'|'assistant', 'content': str}] -> reply text"""
    if LLM_PROVIDER == "mock":
        return _mock(messages, system)
    if LLM_PROVIDER == "gemini":
        body = {"contents": [{"role": "user" if m["role"] == "user" else "model",
                              "parts": [{"text": m["content"]}]} for m in messages]}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        r = _post_retry(
            f"https://generativelanguage.googleapis.com/v1beta/models/{LLM_MODEL}:generateContent",
            headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, json=body, timeout=300)
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    if LLM_PROVIDER == "anthropic":
        r = _check(requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
            json={"model": LLM_MODEL, "max_tokens": 8000, "system": system, "messages": messages},
            timeout=300))
        return "".join(b.get("text", "") for b in r.json()["content"])
    raise RuntimeError("Unknown LLM_PROVIDER " + LLM_PROVIDER)


def ask_json(system, user, tries=3):
    last = None
    for _ in range(tries):
        text = ask([{"role": "user", "content": user}], system)
        try:
            text = re.sub(r"```(?:json)?", "", text)
            return json.loads(text[text.find("{"): text.rfind("}") + 1])
        except Exception as e:
            last = e
    raise RuntimeError(f"The AI did not return valid JSON: {last}")


def _mock(messages, system):
    last = messages[-1]["content"]
    if "TASK:OUTLINE" in system:
        m = re.search(r"OTHER_SHOTS=(\d+) SONG_SHOTS=(\d+)", last)
        other, song = int(m[1]), int(m[2])
        a = other // 2
        scenes = [{"name": "Act one", "beat": "Setup.", "shots": a, "song": False}]
        if song:
            scenes.append({"name": "Song", "beat": "Dance.", "shots": song, "song": True})
        scenes.append({"name": "Act two", "beat": "Ending.", "shots": other - a, "song": False})
        return json.dumps({"title": "Test film", "style": "test style", "character_bible": "test hero",
                           "end_text": "nirobo.pages.dev", "scenes": scenes})
    if "TASK:SCENE" in system:
        n = int(re.search(r"N_SHOTS=(\d+)", last)[1])
        return json.dumps({"shots": [{"prompt": f"mock shot {i + 1}", "narration": ""} for i in range(n)]})
    return "mock reply"
