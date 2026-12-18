import json, os, re
import requests
from config import LLM_PROVIDER, LLM_MODEL


def _check(r):
    if r.status_code >= 400:
        raise RuntimeError(f"LLM error {r.status_code}: {r.text[:300]}")
    return r


def ask(messages, system=""):
    """messages: [{'role': 'user'|'assistant', 'content': str}] -> reply text"""
    if LLM_PROVIDER == "mock":
        return _mock(messages, system)
    if LLM_PROVIDER == "gemini":
        body = {"contents": [{"role": "user" if m["role"] == "user" else "model",
                              "parts": [{"text": m["content"]}]} for m in messages]}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        r = _check(requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{LLM_MODEL}:generateContent",
            headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, json=body, timeout=180))
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    if LLM_PROVIDER == "anthropic":
        r = _check(requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
            json={"model": LLM_MODEL, "max_tokens": 8000, "system": system, "messages": messages},
            timeout=180))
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
