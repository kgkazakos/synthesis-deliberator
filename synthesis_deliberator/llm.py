"""Model layer for synthesis-deliberator.

The model's interpretations are the product. One reasoning-model call completes the set to
three competing interpretations of the evidence: all three when the researcher supplied
none, or the missing ones when they supplied one or two. The model must differ from the
researcher's readings and never edits them; the engine appends the model's readings with
origin "model" and verifies every reading with the same rules. Any confidence, ranking or
preference the model returns is dropped on parse.

Reasoning effort is set explicitly (default medium) and sent only to reasoning-capable models.
Every model call has a hard wall-clock limit (default 300 s, --timeout or CPR_LLM_TIMEOUT);
on timeout the rule-based result stands and the note says so.
No sampling parameters (temperature, top_p, top_k) are ever sent.

If the call fails or the reply is unusable, the report equals the --no-llm report apart
from a visible note that names the error. This module never mutates the report it is given.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import re
import threading
from dataclasses import replace
from typing import Any, Optional

from .engine import parse_interpretation, with_interpretations
from .models import TARGET_COUNT, Interpretation, Report

DEFAULT_MODEL = "anthropic/claude-opus-5-5"  # reasoning is the product: default to the strongest reasoner
MODEL_ENV = "CPR_LLM_MODEL"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_EFFORT = "medium"
EFFORT_ENV = "CPR_LLM_EFFORT"
DEFAULT_TIMEOUT = 300.0  # seconds of wall-clock time per model call
TIMEOUT_ENV = "CPR_LLM_TIMEOUT"
_SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{20,})")


def resolve_model(model: Optional[str] = None) -> str:
    """Any litellm-routable id. Precedence: --model, then CPR_LLM_MODEL, then the default."""
    return model or os.environ.get(MODEL_ENV) or DEFAULT_MODEL


def resolve_effort(effort: Optional[str] = None) -> str:
    """Reasoning effort. Precedence: --effort, then CPR_LLM_EFFORT, then medium."""
    value = effort or os.environ.get(EFFORT_ENV) or DEFAULT_EFFORT
    if value not in EFFORTS:
        raise ValueError(f"Unknown reasoning effort {value!r} (from {EFFORT_ENV} or --effort); "
                         f"use one of: {', '.join(EFFORTS)}.")
    return value


def resolve_timeout(timeout: Optional[float] = None) -> float:
    """Wall-clock seconds per model call. Precedence: --timeout, then CPR_LLM_TIMEOUT, then 300."""
    raw: Any = timeout if timeout is not None else os.environ.get(TIMEOUT_ENV)
    if raw is None or raw == "":
        return DEFAULT_TIMEOUT
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"Timeout must be a number of seconds, got {raw!r} (from {TIMEOUT_ENV} or --timeout).")
    if value <= 0:
        raise ValueError(f"Timeout must be more than 0 seconds, got {raw!r} (from {TIMEOUT_ENV} or --timeout).")
    return value


class CallTimeout(TimeoutError):
    """The model call did not finish within the wall-clock limit."""


def _with_deadline(fn, seconds: float):
    """Run fn() and wait at most `seconds` of wall-clock time for it.

    litellm's own `timeout` bounds each network read, so a connection that stalls while
    still open can run far past it. This is a real limit: fn runs in a daemon thread and is
    abandoned when time is up. It works off the main thread too (Streamlit), so no signals.
    """
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # handed to the caller below
            box["error"] = exc

    worker = threading.Thread(target=run, name="cpr-model-call", daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise CallTimeout(f"no reply within {seconds:g} s (the time limit; raise it with --timeout "
                          f"or {TIMEOUT_ENV})")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _reasoning_kwargs(model: str, effort: str) -> dict[str, str]:
    """Send reasoning_effort only to models litellm knows can reason; litellm maps it per provider."""
    try:
        import litellm

        with _silenced():  # litellm prints a provider banner for ids it does not know

            supported = bool(litellm.supports_reasoning(model=model))
    except Exception:
        supported = False
    return {"reasoning_effort": effort} if supported else {}


def _clean(text: object) -> str:
    """One line, at most 1000 characters, with anything key-like redacted."""
    line = " ".join(str(text).split())
    return _SECRET.sub("[redacted]", line)[:1000]


class ModelRefused(RuntimeError):
    """The provider returned no content (a refusal or an empty reply)."""


def _usage(resp: Any) -> dict[str, int]:
    u = resp.get("usage") if hasattr(resp, "get") else getattr(resp, "usage", None)
    if u is None:
        return {"calls": 1, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    get = (lambda o, k: o.get(k) if hasattr(o, "get") else getattr(o, k, None))
    details = get(u, "completion_tokens_details")
    reasoning = get(details, "reasoning_tokens") if details is not None else None
    return {"calls": 1, "input_tokens": int(get(u, "prompt_tokens") or 0),
            "output_tokens": int(get(u, "completion_tokens") or 0), "reasoning_tokens": int(reasoning or 0)}


@contextlib.contextmanager
def _silenced():
    """litellm prints banners to stdout/stderr that corrupt JSON output. Swallow them."""
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        yield


def _call_model(prompt: str, model: str, effort: str,
                timeout: Optional[float] = None) -> tuple[str, dict[str, int], Optional[str]]:
    """One model call. Returns (content, usage, effort actually sent). Raises ModelRefused on no
    content and CallTimeout when the wall-clock limit passes."""
    import litellm  # lazy: --no-llm paths never import it

    extra = _reasoning_kwargs(model, effort)
    seconds = resolve_timeout(timeout)
    with _silenced():
        resp = _with_deadline(lambda: litellm.completion(
            model=model, messages=[{"role": "user", "content": prompt}], timeout=seconds, **extra), seconds)
    msg = resp["choices"][0]["message"]
    content = msg.get("content") if hasattr(msg, "get") else getattr(msg, "content", None)
    if not content:
        refusal = msg.get("refusal") if hasattr(msg, "get") else getattr(msg, "refusal", None)
        raise ModelRefused(str(refusal or "empty reply"))
    return content, _usage(resp), extra.get("reasoning_effort")


def build_prompt(report: Report, needed: int) -> str:
    evidence = [
        f"- {e.id} (participant: {e.participant or 'unspecified'}; source: {e.source or 'unspecified'}"
        f"{'; synthetic' if e.syntheticity > 0 else ''}): {e.text}"
        for e in report.evidence
    ] or ["- none supplied"]
    held = [
        f"- {i.id}: {i.statement} (supports: {', '.join(i.supports) or 'none'}; "
        f"strains: {', '.join(i.strains) or 'none'})"
        for i in report.interpretations
    ]
    if held:
        task = (
            f"The researcher already holds {len(held)} interpretation{'s' if len(held) > 1 else ''} "
            "(read-only; do not restate, edit or improve them):\n" + "\n".join(held) + "\n\n"
            f"Write {needed} more interpretation{'s' if needed > 1 else ''}. Each must be a genuinely "
            "different account of the evidence from the researcher's and from each other: a different "
            "mechanism, not the same story reworded or narrowed."
        )
    else:
        task = (
            f"Write {needed} competing interpretations of this evidence. Each must be a genuinely "
            "different account: a different mechanism, not the same story reworded or narrowed."
        )
    return (
        "You are helping a human researcher synthesise qualitative research evidence slowly. "
        "The goal is to hold several competing interpretations open before the researcher "
        "settles on one.\n\n"
        "Rules:\n"
        "- Write as a single analyst. Interpretations are hypotheses about the evidence, not "
        "personas, voices, stakeholders or opposing sides. Do not role-play.\n"
        "- Cite only evidence ids from the list below. Never invent evidence, quotes, "
        "participants, studies, statistics or citations.\n"
        "- For each interpretation, list the evidence it explains ('supports') and the evidence "
        "it struggles to explain ('strains'). Be honest about strains; every reading should have some.\n"
        "- 'discriminator' is one observation the researcher could still collect that would "
        "tell this reading apart from the others.\n"
        "- Do not say which interpretation is true, best or most likely. No confidence, "
        "probability or ranking. The researcher decides.\n\n"
        f"Research question: {report.question or 'not stated'}\n\n"
        "Evidence:\n" + "\n".join(evidence) + "\n\n" + task + "\n\n"
        "Return JSON only:\n"
        '{"interpretations": [{"statement": "...", "mechanism": "...", "supports": ["E1"], '
        '"strains": ["E4"], "assumptions": ["..."], "discriminator": "..."}]}'
    )


def parse_interpretations(text: str, needed: int, taken: set[str]) -> Optional[list[Interpretation]]:
    """Parse the model's JSON reply into model-origin interpretations with fresh ids.

    Returns None if nothing usable came back. Ids are M1, M2, ... skipping any already taken,
    so a model reading can never replace a researcher's.
    """
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return None
    data: Any = json.loads(m.group(0))
    items = data.get("interpretations") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return None
    out: list[Interpretation] = []
    n = 0
    for item in items:
        if len(out) >= needed:
            break
        if not isinstance(item, dict) or not str(item.get("statement") or "").strip():
            continue
        n += 1
        while f"M{n}" in taken:
            n += 1
        clean = {k: v for k, v in item.items() if k != "id"}
        out.append(parse_interpretation(clean, f"M{n}", "model"))
    return out or None


def enrich(report: Report, model: Optional[str] = None, effort: Optional[str] = None,
           timeout: Optional[float] = None) -> Report:
    """Return a copy of the report with the model's interpretations appended and verified.

    Researcher interpretations, readiness findings and the evidence are carried over
    unchanged. On any failure the result equals the --no-llm report apart from `model_note`.
    """
    model = resolve_model(model)
    effort = resolve_effort(effort)
    timeout = resolve_timeout(timeout)
    base = copy.deepcopy(report)
    needed = TARGET_COUNT - len(base.interpretations)
    if needed <= 0:
        return replace(base, model_note=f"{len(base.interpretations)} interpretations supplied; "
                                        "model not called")
    try:
        text, usage, sent = _call_model(build_prompt(base, needed), model, effort, timeout)
    except ModelRefused as exc:
        return replace(base, model_note=f"model returned no content ({model}): {_clean(exc)}")
    except Exception as exc:  # never swallowed: the note names the error; the rule-based result stands
        return replace(base, model_note=f"model call failed ({model}): {type(exc).__name__}: {_clean(exc)}")
    try:
        added = parse_interpretations(text, needed, {i.id for i in base.interpretations})
        reason = "no interpretations with a statement"
    except (ValueError, TypeError, AttributeError) as exc:
        added, reason = None, f"{type(exc).__name__}: {_clean(exc)}"
    if not added:
        return replace(base, model_note=f"model reply unusable ({model}): {reason}", effort=sent, usage=usage)
    return replace(with_interpretations(base, added), model=model, effort=sent, usage=usage)
