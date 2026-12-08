"""Minimal Groq client (OpenAI-compatible chat completions)."""
import os

import httpx

URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"


class LLMError(RuntimeError):
    def __init__(self, message, status=502):
        super().__init__(message)
        self.status = status


def groq_complete(messages, tools):
    """Return the assistant message (role, content, tool_calls)."""
    body = dict(model=os.environ.get("GROQ_MODEL") or DEFAULT_MODEL,
                messages=messages, temperature=0.1,
                max_completion_tokens=1200)
    if tools:
        body.update(tools=tools, tool_choice="auto")
    try:
        r = httpx.post(URL, json=body, timeout=60, headers={
            "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"})
    except httpx.HTTPError as exc:
        raise LLMError(f"could not reach Groq: {type(exc).__name__}") from exc
    if r.status_code == 429:
        raise LLMError("Groq rate limit reached; try again in a minute", 429)
    if r.status_code != 200:
        try:
            detail = r.json()["error"]["message"]
        except Exception:  # noqa: BLE001
            detail = "unexpected response"
        raise LLMError(f"Groq error {r.status_code}: {detail[:300]}")
    msg = r.json()["choices"][0]["message"]
    # Drop provider-only fields (e.g. reasoning) before sending it back.
    out = dict(role="assistant", content=msg.get("content") or "")
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    return out
