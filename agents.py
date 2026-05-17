"""Gemini client and per-agent calls. Returns plain Python dicts.

We use `response_mime_type='application/json'` so the model returns parseable JSON,
then have a single repair retry if parsing still fails.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from typing import Any

import google.generativeai as genai
from google.api_core import exceptions as gax_exceptions

import prompts

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]

log = logging.getLogger("lexguard.agents")

_MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


class _GeminiState:
    """Mutable singleton that owns Gemini configuration + rate-limit state.

    Avoids `global` statements while keeping the simple module-level call sites.
    """

    def __init__(self, rpm: int) -> None:
        self.rpm = rpm
        self.lock = threading.Lock()
        self.recent_calls: list[float] = []  # rolling 60s window
        self.configured = False
        self.last_key: str | None = None

    def rate_limit_wait(self) -> None:
        """Block until we're under `rpm` calls in the last 60 seconds."""
        while True:
            with self.lock:
                now = time.time()
                cutoff = now - 60.0
                self.recent_calls = [t for t in self.recent_calls if t > cutoff]
                if len(self.recent_calls) < self.rpm:
                    self.recent_calls.append(now)
                    return
                sleep_for = max(0.05, 60.0 - (now - self.recent_calls[0]) + 0.1)
            time.sleep(min(sleep_for, 5.0))


# Free tier: 15 RPM on gemini-2.5-flash. We cap at GEMINI_RPM (default 14) to
# leave headroom and avoid 429s. All Gemini calls go through this limiter.
_STATE = _GeminiState(rpm=int(os.getenv("GEMINI_RPM", "14")))


def _rate_limit_wait() -> None:
    """Module-level shim kept for backwards compatibility with existing callers."""
    _STATE.rate_limit_wait()


def _resolve_api_key() -> str:
    """Resolve the Gemini API key from env on every call.

    We re-read on each call (and re-load .env) so the user can hot-swap a
    rate-limited key into .env without restarting the app.
    """
    if load_dotenv is not None:
        try:
            load_dotenv(override=True)
        except OSError:  # malformed .env, missing perms - fall through to env vars
            log.warning("could not reload .env; falling back to existing env vars")
    return (
        os.getenv("GEMINI_API_KEY_FREE")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or os.getenv("GCP_API_KEY")
        or ""
    )


def _ensure_configured() -> None:
    """Ensure the Gemini SDK is configured; reconfigure if the user swapped the key."""
    api_key = _resolve_api_key()
    if not api_key:
        raise RuntimeError(
            "No API key found. Set GEMINI_API_KEY (or GOOGLE_API_KEY / GCP_API_KEY) "
            "in your .env file or HF Space secrets.",
        )
    if api_key != _STATE.last_key:
        genai.configure(api_key=api_key)
        _STATE.last_key = api_key
        log.info("Gemini configured with key prefix %s... (len %d)", api_key[:6], len(api_key))
    _STATE.configured = True


def _model(temperature: float = 0.2, json_mode: bool = True, max_tokens: int = 8192):
    _ensure_configured()
    config: dict[str, Any] = {"temperature": temperature, "max_output_tokens": max_tokens}
    if json_mode:
        config["response_mime_type"] = "application/json"
    return genai.GenerativeModel(_MODEL_NAME, generation_config=config)


def _strip_code_fence(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _parse_json(text: str) -> dict | None:
    if not text:
        return None
    cleaned = _strip_code_fence(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Try to extract the first {...} block
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def _retry_delay_from_exception(exc: Exception) -> float:
    """Pull retry_delay seconds out of a google.api_core 429 exception. Defaults to 5s."""
    try:
        for d in getattr(exc, "details", lambda: [])():
            secs = getattr(getattr(d, "retry_delay", None), "seconds", 0)
            if secs:
                return float(secs) + 0.5
    except Exception:
        pass
    msg = str(exc)
    m = re.search(r"retry_delay\s*\{\s*seconds:\s*(\d+)", msg)
    if m:
        return float(m.group(1)) + 0.5
    return 5.0


def call_gemini_json(
    prompt: str,
    *,
    temperature: float = 0.2,
    retries: int = 3,
    max_tokens: int = 8192,
) -> dict:
    """Call Gemini, expect JSON. Retries on transient errors and parse failures.

    On 429 rate-limit errors we honour the server-suggested retry_delay (capped to 30s).
    """
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            _rate_limit_wait()
            model = _model(temperature=temperature, json_mode=True, max_tokens=max_tokens)
            resp = model.generate_content(prompt)
            text = getattr(resp, "text", "") or ""
            data = _parse_json(text)
            if data is not None:
                return data
            log.warning("Gemini returned non-JSON (attempt %d): %s", attempt, text[:200])
            time.sleep(0.5 * (attempt + 1))
        except gax_exceptions.ResourceExhausted as e:  # 429 rate limit
            last_err = e
            wait = min(_retry_delay_from_exception(e), 30.0)
            log.warning("Gemini 429 rate-limited (attempt %d), sleeping %.1fs", attempt, wait)
            time.sleep(wait)
        except Exception as e:  # network, safety blocks
            last_err = e
            log.warning("Gemini call failed (attempt %d): %s", attempt, str(e)[:200])
            time.sleep(0.8 * (attempt + 1))
    if last_err:
        log.error("Gemini call gave up: %s", str(last_err)[:200])
    return {}


# ---------- Per-agent helpers ----------


def classify_doc_type(document_excerpt: str) -> dict:
    prompt = prompts.DOC_TYPE_PROMPT.format(
        doc_types=", ".join(prompts.DOC_TYPES),
        document_excerpt=document_excerpt[:6000],
    )
    return call_gemini_json(prompt, temperature=0.0)


def classify_clause(clause_text: str, doc_type: str, user_role: str) -> dict:
    prompt = prompts.CLASSIFIER_PROMPT.format(
        categories=", ".join(prompts.CATEGORIES),
        doc_type=doc_type,
        user_role=user_role,
        clause_text=clause_text,
    )
    return call_gemini_json(prompt, temperature=0.0)


def advocate_clause(clause_text: str, doc_type: str, user_role: str) -> dict:
    prompt = prompts.ADVOCATE_PROMPT.format(
        user_role=user_role,
        doc_type=doc_type,
        clause_text=clause_text,
    )
    return call_gemini_json(prompt, temperature=0.4)


def counterparty_clause(clause_text: str, doc_type: str, user_role: str) -> dict:
    prompt = prompts.COUNTERPARTY_PROMPT.format(
        user_role=user_role,
        doc_type=doc_type,
        clause_text=clause_text,
    )
    return call_gemini_json(prompt, temperature=0.2)


def analyse_clauses_batch(
    clauses: list[tuple[int, str]], doc_type: str, user_role: str
) -> list[dict]:
    """Analyse N clauses in a SINGLE Gemini call. clauses: list of (clause_id, text).

    Returns a list of {clause_id, classifier, advocate, counterparty, judge} dicts.
    Returns [] on hard failure - caller should fall back to per-clause.
    """
    if not clauses:
        return []
    blocks = []
    for cid, text in clauses:
        snippet = text.strip()
        blocks.append(f"[CLAUSE id={cid}]\n{snippet}\n[/CLAUSE]")
    prompt = prompts.BATCH_COMBINED_PROMPT.format(
        n=len(clauses),
        categories=", ".join(prompts.CATEGORIES),
        doc_type=doc_type,
        user_role=user_role,
        clauses_block="\n\n".join(blocks),
    )
    # Bigger output cap because this call returns N analyses
    out = call_gemini_json(
        prompt,
        temperature=0.2,
        retries=2,
        max_tokens=min(8192, 1500 + 1500 * len(clauses)),
    )
    if not out:
        return []
    items = out.get("analyses") if isinstance(out, dict) else None
    if not isinstance(items, list):
        return []
    return items


def analyse_clause_combined(clause_text: str, doc_type: str, user_role: str) -> dict:
    """Run all 4 agent perspectives in a single Gemini call.

    Returns a dict with top-level keys: classifier, advocate, counterparty, judge.
    Empty dict on hard failure.
    """
    prompt = prompts.COMBINED_PROMPT.format(
        categories=", ".join(prompts.CATEGORIES),
        doc_type=doc_type,
        user_role=user_role,
        clause_text=clause_text,
    )
    return call_gemini_json(prompt, temperature=0.2)


def judge_clause(
    clause_text: str,
    doc_type: str,
    user_role: str,
    classifier_json: dict,
    advocate_json: dict,
    counterparty_json: dict,
) -> dict:
    prompt = prompts.JUDGE_PROMPT.format(
        user_role=user_role,
        doc_type=doc_type,
        clause_text=clause_text,
        classifier_json=json.dumps(classifier_json, ensure_ascii=False),
        advocate_json=json.dumps(advocate_json, ensure_ascii=False),
        counterparty_json=json.dumps(counterparty_json, ensure_ascii=False),
    )
    return call_gemini_json(prompt, temperature=0.2)


# ---------- Scenario simulator (streaming chat) ----------


def scenario_chat(
    user_message: str,
    history: list[tuple[str, str]],
    doc_type: str,
    user_role: str,
    clauses_block: str,
) -> str:
    """One-shot scenario answer. We pass full history each turn for simplicity."""
    _ensure_configured()
    system = prompts.SCENARIO_SYSTEM.format(
        doc_type=doc_type,
        user_role=user_role,
        clauses_block=clauses_block,
    )
    model = genai.GenerativeModel(
        _MODEL_NAME,
        system_instruction=system,
        generation_config={"temperature": 0.3, "max_output_tokens": 1500},
    )
    contents: list[dict] = []
    for u, a in history:
        if u:
            contents.append({"role": "user", "parts": [u]})
        if a:
            contents.append({"role": "model", "parts": [a]})
    contents.append({"role": "user", "parts": [user_message]})
    try:
        resp = model.generate_content(contents)
        return getattr(resp, "text", "") or "(no response)"
    except Exception as e:
        log.error("scenario_chat failed: %s", e)
        return f"Sorry, I hit an error talking to the model: {e}"
