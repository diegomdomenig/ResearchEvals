"""Thin Massive REST client: auth via header, retries, pagination.

The API key is read from the MASSIVE_API_KEY env var or the project's .env and
sent only in the Authorization header, so it never appears in URLs or logs.
"""
from __future__ import annotations

import os
import random
import threading
import time
from typing import Any, Iterator

import requests

from .config import ROOT

BASE_URL = "https://api.massive.com"


def _load_key() -> str:
    key = os.environ.get("MASSIVE_API_KEY")
    if key:
        return key.strip()
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("MASSIVE_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("MASSIVE_API_KEY not set (env or .env)")


class MassiveError(RuntimeError):
    def __init__(self, status: int, msg: str):
        super().__init__(f"HTTP {status}: {msg}")
        self.status = status


class Massive:
    def __init__(self, max_retries: int = 6, timeout: float = 120.0):
        self._key = _load_key()
        self._local = threading.local()
        self.max_retries = max_retries
        self.timeout = timeout

    def _session(self) -> requests.Session:
        s = getattr(self._local, "s", None)
        if s is None:
            s = requests.Session()
            s.headers["Authorization"] = f"Bearer {self._key}"
            self._local.s = s
        return s

    def get_url(self, url: str, params: dict[str, Any] | None = None) -> dict:
        """GET an absolute URL (used for next_url) or a path relative to BASE_URL."""
        if url.startswith("/"):
            url = BASE_URL + url
        for attempt in range(self.max_retries + 1):
            try:
                r = self._session().get(url, params=params, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as e:
                if attempt == self.max_retries:
                    raise
                time.sleep(min(60, 2 ** attempt + random.random()))
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                time.sleep(min(60, 2 ** attempt + random.random()))
                continue
            raise MassiveError(r.status_code, r.text[:300])
        raise AssertionError("unreachable")

    def get(self, path: str, **params: Any) -> dict:
        return self.get_url(path, {k: v for k, v in params.items() if v is not None})

    def paginate(self, path: str, **params: Any) -> Iterator[list[dict]]:
        """Yield each page's `results` list, following next_url."""
        body = self.get(path, **params)
        while True:
            res = body.get("results") or []
            yield res
            nxt = body.get("next_url")
            if not nxt or not res:
                return
            body = self.get_url(nxt)

    def get_all(self, path: str, **params: Any) -> list[dict]:
        out: list[dict] = []
        for page in self.paginate(path, **params):
            out.extend(page)
        return out
