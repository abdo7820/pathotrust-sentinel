"""Access control for the public deployment.

CHAT_PASSWORD  required for /chat (the chat stays off without it).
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
    return bool(os.environ.get("GROQ_API_KEY") and os.environ.get("CHAT_PASSWORD"))


def check_chat_password(provided):
    if not chat_enabled():
        raise HTTPException(
            503, "chat is off: set GROQ_API_KEY and CHAT_PASSWORD on the server")
    if not _same(provided, os.environ["CHAT_PASSWORD"]):
        raise HTTPException(401, "wrong chat password")
