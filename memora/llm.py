"""Small, dependency-free LLM client shared by the extractor and the answerer.

Providers (selected with ``MEMORA_LLM_PROVIDER``):
  ollama     free local models through Ollama's OpenAI-compatible endpoint (no key needed)
  openai     any OpenAI-compatible server: OpenAI, vLLM, LM Studio, llama.cpp, Groq, OpenRouter...
  anthropic  Anthropic Messages API

Configuration (environment variables only; keys are never read from files or arguments of the API):
  MEMORA_LLM_PROVIDER   ollama | openai (default) | anthropic
  MEMORA_LLM_MODEL      model name (defaults: ollama -> llama3.2:3b, openai -> gpt-4o-mini)
  MEMORA_LLM_BASE_URL   override the endpoint (falls back to OPENAI_BASE_URL for openai)
  MEMORA_LLM_API_KEY    key (falls back to OPENAI_API_KEY / ANTHROPIC_API_KEY)
  MEMORA_LLM_TIMEOUT    seconds per request (default 60)
  MEMORA_LLM_MAX_RETRIES  retries on 429/5xx/timeouts (default 2)

Everything that can go wrong surfaces as an ``LLMError`` subclass so callers can degrade gracefully.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Mapping
from urllib.parse import urlparse

import httpx

log = logging.getLogger("memora.llm")

OLLAMA_URL = "http://localhost:11434/v1"
OPENAI_URL = "https://api.openai.com/v1"
ANTHROPIC_URL = "https://api.anthropic.com"
DEFAULT_MODELS = {"ollama": "llama3.2:3b", "openai": "gpt-4o-mini", "anthropic": "claude-haiku-4-5"}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


class LLMError(Exception):
    """Base class: any failure to obtain a usable completion."""


class LLMConfigError(LLMError):
    """Missing or invalid configuration (e.g. no API key). Never retried."""


class LLMRateLimitError(LLMError):
    """HTTP 429 that persisted after all retries."""


class LLMTransportError(LLMError):
    """Timeouts, connection failures and 5xx responses that persisted after all retries."""


class LLMResponseError(LLMError):
    """The server answered, but not with a usable completion."""


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "openai"
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    timeout: float = 60.0
    max_retries: int = 2
    json_mode: bool = True

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "LLMConfig":
        env = os.environ if env is None else env
        provider = env.get("MEMORA_LLM_PROVIDER", "openai").strip().lower()
        if provider not in DEFAULT_MODELS:
            raise LLMConfigError(f"MEMORA_LLM_PROVIDER must be one of {sorted(DEFAULT_MODELS)}, got {provider!r}")
        base = env.get("MEMORA_LLM_BASE_URL") or {
            "ollama": OLLAMA_URL, "openai": env.get("OPENAI_BASE_URL", OPENAI_URL), "anthropic": ANTHROPIC_URL}[provider]
        key = env.get("MEMORA_LLM_API_KEY") or env.get("ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY", "")
        try:
            timeout, retries = float(env.get("MEMORA_LLM_TIMEOUT", 60)), int(env.get("MEMORA_LLM_MAX_RETRIES", 2))
        except ValueError as e:
            raise LLMConfigError(f"invalid MEMORA_LLM_TIMEOUT / MEMORA_LLM_MAX_RETRIES: {e}") from e
        return cls(provider=provider, model=env.get("MEMORA_LLM_MODEL") or DEFAULT_MODELS[provider],
                   base_url=base.rstrip("/"), api_key=key, timeout=timeout, max_retries=max(0, retries),
                   json_mode=env.get("MEMORA_LLM_JSON_MODE", "1") != "0")

    @property
    def is_remote(self) -> bool:
        """True when prompts (which contain user data) leave this machine."""
        return (urlparse(self.base_url or OPENAI_URL).hostname or "") not in LOCAL_HOSTS

    @property
    def needs_key(self) -> bool:
        return self.provider == "anthropic" or (self.provider == "openai" and self.is_remote)

    @property
    def missing_credentials(self) -> bool:
        return self.needs_key and not self.api_key


@dataclass
class LLMResponse:
    text: str
    model: str = ""
    prompt_tokens: int | None = None       # provider-reported; None when the server did not say
    completion_tokens: int | None = None
    latency_ms: float = 0.0
    attempts: int = 1


@dataclass
class LLMClient:
    config: LLMConfig = field(default_factory=LLMConfig.from_env)
    transport: httpx.BaseTransport | None = None            # injectable for tests
    sleep: Callable[[float], None] = time.sleep              # injectable for tests

    def chat(self, system: str | None, user: str, *, json_mode: bool = False, temperature: float = 0.0,
             max_tokens: int = 1024) -> LLMResponse:
        """One system + one user message in, text out. Raises LLMError subclasses only."""
        c = self.config
        if c.missing_credentials:
            raise LLMConfigError(f"no API key for provider '{c.provider}' (set MEMORA_LLM_API_KEY)")
        use_json = json_mode and c.json_mode and c.provider != "anthropic"
        t0 = time.perf_counter()
        try:
            resp, attempts = self._post_with_retry(use_json, system, user, temperature, max_tokens)
            if resp.status_code == 400 and use_json:     # some servers reject response_format: retry once without it
                log.info("server rejected json mode; retrying without it")
                resp, more = self._post_with_retry(False, system, user, temperature, max_tokens)
                attempts += more
        except httpx.HTTPError as e:
            raise LLMTransportError(f"{type(e).__name__}: {e}") from e
        out = self._parse(resp)
        out.latency_ms, out.attempts = (time.perf_counter() - t0) * 1000, attempts
        return out

    # -------------------------------------------------------------- internals
    def _request(self, use_json: bool, system: str | None, user: str, temperature: float, max_tokens: int):
        c = self.config
        if c.provider == "anthropic":
            headers = {"x-api-key": c.api_key, "anthropic-version": "2023-06-01"}
            body: dict = {"model": c.model, "max_tokens": max_tokens, "temperature": temperature,
                          "messages": [{"role": "user", "content": user}]}
            if system:
                body["system"] = system
            return f"{c.base_url}/v1/messages", headers, body
        headers = {"Authorization": f"Bearer {c.api_key}"} if c.api_key else {}
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        body = {"model": c.model, "temperature": temperature, "max_tokens": max_tokens, "messages": msgs}
        if use_json:
            body["response_format"] = {"type": "json_object"}
        return f"{c.base_url}/chat/completions", headers, body

    def _post_with_retry(self, use_json, system, user, temperature, max_tokens) -> tuple[httpx.Response, int]:
        url, headers, body = self._request(use_json, system, user, temperature, max_tokens)
        last: Exception | None = None
        with httpx.Client(transport=self.transport, timeout=self.config.timeout) as http:
            for attempt in range(1, self.config.max_retries + 2):
                r: httpx.Response | None = None
                try:
                    r = http.post(url, headers=headers, json=body)
                except (httpx.TimeoutException, httpx.TransportError) as e:
                    last = e
                    log.warning("LLM request failed (%s), attempt %d", type(e).__name__, attempt)
                else:
                    if r.status_code != 429 and r.status_code < 500:
                        return r, attempt
                    last = LLMRateLimitError("HTTP 429") if r.status_code == 429 else LLMTransportError(f"HTTP {r.status_code}")
                    log.warning("LLM HTTP %d, attempt %d", r.status_code, attempt)
                if attempt <= self.config.max_retries:
                    self.sleep(self._backoff(attempt, r))
        raise last if last else LLMTransportError("request failed")

    @staticmethod
    def _backoff(attempt: int, resp: httpx.Response | None) -> float:
        ra = resp.headers.get("retry-after") if resp is not None else None
        try:
            if ra is not None:
                return min(30.0, max(0.0, float(ra)))
        except ValueError:
            pass
        return min(30.0, 0.5 * 2 ** (attempt - 1))

    def _parse(self, r: httpx.Response) -> LLMResponse:
        if r.status_code in (401, 403):
            raise LLMConfigError(f"authentication failed (HTTP {r.status_code})")
        if r.status_code >= 400:
            raise LLMResponseError(f"HTTP {r.status_code}: {r.text[:200]}")
        try:
            data = r.json()
            if self.config.provider == "anthropic":
                text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
                u = data.get("usage") or {}
                pt, ct = u.get("input_tokens"), u.get("output_tokens")
            else:
                text = data["choices"][0]["message"]["content"] or ""
                u = data.get("usage") or {}
                pt, ct = u.get("prompt_tokens"), u.get("completion_tokens")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
            raise LLMResponseError(f"unexpected response shape: {type(e).__name__}: {e}") from e
        return LLMResponse(text=text, model=str(data.get("model", self.config.model)), prompt_tokens=pt, completion_tokens=ct)
