"""Tests for pure helpers in agents.py.

We deliberately avoid hitting the Gemini network — only the parsing,
rate-limiting, and configuration-resolution helpers are exercised.
"""

from __future__ import annotations

import time
from unittest.mock import patch

import pytest

import agents

# ---------------- _strip_code_fence ----------------

def test_strip_code_fence_plain_passthrough():
    assert agents._strip_code_fence('{"a": 1}') == '{"a": 1}'


def test_strip_code_fence_strips_json_fence():
    raw = '```json\n{"a": 1}\n```'
    assert agents._strip_code_fence(raw) == '{"a": 1}'


def test_strip_code_fence_strips_bare_fence():
    raw = '```\n{"a": 1}\n```'
    assert agents._strip_code_fence(raw) == '{"a": 1}'


def test_strip_code_fence_handles_extra_whitespace():
    raw = "  ```json\n  {\"x\": 2}  \n  ```  "
    assert agents._strip_code_fence(raw) == '{"x": 2}'


# ---------------- _parse_json ----------------

def test_parse_json_returns_none_for_empty():
    assert agents._parse_json("") is None


def test_parse_json_parses_valid():
    assert agents._parse_json('{"a": 1, "b": "x"}') == {"a": 1, "b": "x"}


def test_parse_json_parses_fenced():
    assert agents._parse_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_parse_json_extracts_first_object_from_noise():
    """If the model rambles before/after the JSON, we recover the JSON object."""
    noisy = (
        'Sure! Here is the JSON:\n{"verdict": "ok", "score": 3}\n'
        "Let me know if you need more."
    )
    assert agents._parse_json(noisy) == {"verdict": "ok", "score": 3}


def test_parse_json_returns_none_for_irreparable():
    assert agents._parse_json("not json at all, sorry") is None


# ---------------- _resolve_api_key ----------------

def test_resolve_api_key_reads_gemini_first(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "primary")
    monkeypatch.setenv("GOOGLE_API_KEY", "secondary")
    monkeypatch.delenv("GEMINI_API_KEY_FREE", raising=False)
    # _resolve_api_key reloads .env, which can override; force isolation:
    with patch.object(agents, "load_dotenv", None):
        assert agents._resolve_api_key() == "primary"


def test_resolve_api_key_falls_back_to_google(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY_FREE", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "fallback")
    with patch.object(agents, "load_dotenv", None):
        assert agents._resolve_api_key() == "fallback"


def test_resolve_api_key_returns_empty_when_none_set(monkeypatch):
    for k in ("GEMINI_API_KEY_FREE", "GEMINI_API_KEY", "GOOGLE_API_KEY", "GCP_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    with patch.object(agents, "load_dotenv", None):
        assert agents._resolve_api_key() == ""


# ---------------- _GeminiState rate-limiter ----------------

def test_rate_limit_state_admits_under_quota():
    state = agents._GeminiState(rpm=5)
    start = time.time()
    for _ in range(5):
        state.rate_limit_wait()
    # 5 calls under 5 rpm should be ~instant
    assert time.time() - start < 0.5


def test_rate_limit_state_blocks_over_quota(monkeypatch):
    state = agents._GeminiState(rpm=2)

    sleep_calls: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)
        # Drop the oldest entry to break the loop on next iteration
        if state.recent_calls:
            state.recent_calls.pop(0)

    monkeypatch.setattr(agents.time, "sleep", fake_sleep)

    state.rate_limit_wait()
    state.rate_limit_wait()
    state.rate_limit_wait()  # this would normally block

    # The third call should have triggered exactly one fake-sleep
    assert sleep_calls, "Expected rate limiter to call time.sleep on the 3rd request"
    assert all(s > 0 for s in sleep_calls)


# ---------------- _ensure_configured behaviour ----------------

def test_ensure_configured_raises_without_key(monkeypatch):
    for k in ("GEMINI_API_KEY_FREE", "GEMINI_API_KEY", "GOOGLE_API_KEY", "GCP_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    with (
        patch.object(agents, "load_dotenv", None),
        pytest.raises(RuntimeError, match="No API key found"),
    ):
        agents._ensure_configured()


def test_ensure_configured_caches_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-abc")
    fake_state = agents._GeminiState(rpm=14)
    monkeypatch.setattr(agents, "_STATE", fake_state)

    configures: list[str] = []

    def fake_configure(api_key: str) -> None:
        configures.append(api_key)

    monkeypatch.setattr(agents.genai, "configure", fake_configure)
    with patch.object(agents, "load_dotenv", None):
        agents._ensure_configured()
        agents._ensure_configured()  # should NOT re-configure (same key)
    assert configures == ["test-key-abc"]
    assert fake_state.last_key == "test-key-abc"
    assert fake_state.configured is True
