"""Access control for the public deployment.

GROQ_API_KEY  enables the chatbot (the chat stays off without it).
CHAT_PASSWORD  optional; when set, /chat requires it. When it is not
               set there is no password on the chatbot — the chat is
               open as long as Groq is configured.
API_KEY        optional; when set, the data endpoints require it.
"""
import hmac
import os
import threading
import time
from collections import deque

from fastapi import HTTPException


def _same(a, b):
    return hmac.compare_digest((a or "").encode(), (b or "").encode())


class RateLimiter:
    """At most `limit` calls per `window` seconds, server-wide."""

    def __init__(self, limit, window=60.0):
        self.limit, self.window = limit, window
        self.calls = deque()
        self.lock = threading.Lock()

    def check(self):
        now = time.monotonic()
        with self.lock:
            while self.calls and now - self.calls[0] > self.window:
                self.calls.popleft()
            if len(self.calls) >= self.limit:
                raise HTTPException(429, "too many requests; wait a minute")
            self.calls.append(now)


def check_api_key(provided):
    expected = os.environ.get("API_KEY")
    if expected and not _same(provided, expected):
        raise HTTPException(401, "missing or wrong X-API-Key")


def chat_enabled():
    """True when the chatbot can answer: a Groq key is configured.

    A chat password is NOT required for the chatbot to be on; it only
    gates /chat when one is configured (see check_chat_password).
    """
    return bool(os.environ.get("GROQ_API_KEY"))


def check_chat_password(provided):
    """Gate /chat. The password is enforced only when CHAT_PASSWORD is
    set; without one the chatbot is open (as long as Groq is
    configured)."""
    if not os.environ.get("GROQ_API_KEY"):
        raise HTTPException(
            503, "chat is off: set GROQ_API_KEY on the server")
    expected = os.environ.get("CHAT_PASSWORD")
    if expected and not _same(provided, expected):
        raise HTTPException(401, "wrong chat password")
