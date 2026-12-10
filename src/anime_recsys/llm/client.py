"""Minimal OpenAI-compatible chat client (any provider exposing /chat/completions).

Config from environment (or .env): LLM_API_KEY, LLM_BASE_URL, LLM_MODEL.
The ANIME_RECSYS_LLM_* names from v1 are accepted as fallbacks.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests


def load_dotenv(path: str | Path = ".env") -> None:
    """Populate os.environ from a .env file without overriding existing variables."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name) or os.environ.get(f"ANIME_RECSYS_{name}") or default


class LLMClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 model: str | None = None, timeout: float = 60.0) -> None:
        load_dotenv()
        self.api_key = api_key or _env("LLM_API_KEY")
        self.base_url = (base_url or _env("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or _env("LLM_MODEL", "gpt-4.1-mini")
        self.timeout = timeout

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def chat(self, messages: list[dict], temperature: float = 0.3, max_tokens: int = 800,
             retries: int = 4) -> str:
        if not self.available:
            raise RuntimeError("LLM_API_KEY is not set")
        for attempt in range(retries):
            try:
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": self.model, "messages": messages,
                          "temperature": temperature, "max_tokens": max_tokens},
                    timeout=self.timeout,
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]
            except requests.HTTPError:
                # 4xx (bad key, no balance, bad request) will not fix itself: fail fast
                raise
            except requests.RequestException:   # network errors and timeouts: retry
                if attempt == retries - 1:
                    raise
                time.sleep(2 * (attempt + 1))
        raise RuntimeError("LLM request failed")

    def chat_tools(self, messages: list[dict], tools: list[dict], tool_choice: Any = "auto",
                   temperature: float = 0.3, max_tokens: int = 1200) -> tuple[dict, dict]:
        """One tool-calling turn (OpenAI function calling). Returns the assistant message
        (with `tool_calls` when the model calls tools) and the token usage."""
        if not self.available:
            raise RuntimeError("LLM_API_KEY is not set")
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": messages, "tools": tools,
                  "tool_choice": tool_choice, "temperature": temperature,
                  "max_tokens": max_tokens},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        body = resp.json()
        return body["choices"][0]["message"], body.get("usage", {})

    def chat_json(self, messages: list[dict], **kwargs) -> dict:
        """Ask for JSON and parse the first JSON object in the reply."""
        text = self.chat(messages, **kwargs)
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise ValueError(f"no JSON in LLM reply: {text[:200]}")
        return json.loads(match.group(0))
