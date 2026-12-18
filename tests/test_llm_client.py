"""LLM client: retries, rate limits, credentials, provider formats. All offline (httpx.MockTransport)."""
import httpx
import pytest

from memora.llm import (LLMClient, LLMConfig, LLMConfigError, LLMRateLimitError, LLMResponseError, LLMTransportError)


def client(handler, **cfg):
    base = dict(provider="ollama", model="m", base_url="http://localhost:11434/v1", max_retries=2)
    sleeps: list[float] = []
    c = LLMClient(LLMConfig(**{**base, **cfg}), transport=httpx.MockTransport(handler), sleep=sleeps.append)
    return c, sleeps


def ok(text="hi", **extra):
    return httpx.Response(200, json={"model": "m", "choices": [{"message": {"content": text}}],
                                     "usage": {"prompt_tokens": 11, "completion_tokens": 3}, **extra})


def test_openai_compatible_request_and_usage():
    seen = {}

    def h(req):
        seen["body"], seen["url"] = req.read(), str(req.url)
        return ok("hello")
    c, _ = client(h)
    r = c.chat("sys", "usr", json_mode=True)
    assert (r.text, r.prompt_tokens, r.completion_tokens, r.attempts) == ("hello", 11, 3, 1)
    assert seen["url"] == "http://localhost:11434/v1/chat/completions"
    assert b'"response_format"' in seen["body"] and b'"system"' in seen["body"]


def test_anthropic_format():
    seen = {}

    def h(req):
        seen["headers"], seen["body"] = req.headers, req.read()
        return httpx.Response(200, json={"content": [{"type": "text", "text": "yo"}], "usage": {"input_tokens": 5, "output_tokens": 2}})
    c, _ = client(h, provider="anthropic", base_url="https://api.anthropic.com", api_key="k")
    r = c.chat("sys", "usr", json_mode=True)
    assert (r.text, r.prompt_tokens, r.completion_tokens) == ("yo", 5, 2)
    assert seen["headers"]["x-api-key"] == "k" and b'"system"' in seen["body"] and b"response_format" not in seen["body"]


def test_retries_429_honouring_retry_after_then_succeeds():
    calls = []

    def h(req):
        calls.append(1)
        return httpx.Response(429, headers={"retry-after": "3"}) if len(calls) < 3 else ok()
    c, sleeps = client(h)
    assert c.chat(None, "x").attempts == 3
    assert sleeps == [3.0, 3.0]


def test_persistent_429_and_5xx_and_timeout_raise_typed_errors():
    c, sleeps = client(lambda r: httpx.Response(429))
    with pytest.raises(LLMRateLimitError):
        c.chat(None, "x")
    assert len(sleeps) == 2
    c, _ = client(lambda r: httpx.Response(503))
    with pytest.raises(LLMTransportError):
        c.chat(None, "x")

    def boom(req):
        raise httpx.ConnectTimeout("slow")
    c, _ = client(boom)
    with pytest.raises(LLMTransportError):
        c.chat(None, "x")


def test_missing_credentials_fail_fast_without_a_request():
    def never(req):
        raise AssertionError("no request expected")
    c, _ = client(never, provider="openai", base_url="https://api.openai.com/v1", api_key="")
    with pytest.raises(LLMConfigError):
        c.chat(None, "x")


def test_auth_failure_and_bad_shapes():
    c, _ = client(lambda r: httpx.Response(401))
    with pytest.raises(LLMConfigError):
        c.chat(None, "x")
    c, _ = client(lambda r: httpx.Response(200, json={"nope": 1}))
    with pytest.raises(LLMResponseError):
        c.chat(None, "x")
    c, _ = client(lambda r: httpx.Response(200, text="<html>"))
    with pytest.raises(LLMResponseError):
        c.chat(None, "x")


def test_json_mode_rejected_by_server_retries_without_it():
    bodies = []

    def h(req):
        bodies.append(req.read())
        return httpx.Response(400, text="unsupported") if b"response_format" in bodies[-1] else ok("fine")
    c, _ = client(h)
    assert c.chat(None, "x", json_mode=True).text == "fine"
    assert len(bodies) == 2


def test_config_from_env_presets_and_locality():
    c = LLMConfig.from_env({"MEMORA_LLM_PROVIDER": "ollama"})
    assert (c.base_url, c.model, c.is_remote, c.missing_credentials) == ("http://localhost:11434/v1", "llama3.2:3b", False, False)
    c = LLMConfig.from_env({"OPENAI_API_KEY": "k"})
    assert c.is_remote and not c.missing_credentials and c.provider == "openai"
    assert LLMConfig.from_env({}).missing_credentials
    assert LLMConfig.from_env({"MEMORA_LLM_PROVIDER": "openai", "MEMORA_LLM_BASE_URL": "http://127.0.0.1:8000/v1"}).missing_credentials is False
    with pytest.raises(LLMConfigError):
        LLMConfig.from_env({"MEMORA_LLM_PROVIDER": "nope"})
    with pytest.raises(LLMConfigError):
        LLMConfig.from_env({"MEMORA_LLM_TIMEOUT": "abc"})
