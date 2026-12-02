import json

import pytest

from synthesis_deliberator import llm
from synthesis_deliberator.engine import analyze

from test_engine import doc, good_interps


USAGE = {"calls": 1, "input_tokens": 10, "output_tokens": 20, "reasoning_tokens": 5}


def reply(*interps):
    return json.dumps({"interpretations": list(interps)})


def answers(text):
    """A _call_model stand-in that returns `text` as the model's reply."""
    return lambda p, m, e, t=None: (text, USAGE, e)


M_A = {"statement": "Setup stalls waiting on IT to approve SSO", "mechanism": "gatekeeping",
       "supports": ["E3", "E6"], "strains": ["E2"], "assumptions": ["IT owns identity"],
       "discriminator": "SSO step dwell time", "confidence": 0.8, "rank": 1}
M_B = {"statement": "Trial users were never meant to finish setup", "supports": ["E4"],
       "strains": ["E1"], "discriminator": "Intent captured at signup"}
M_C = {"statement": "Pricing page promises a feature setup does not show", "supports": ["E5"],
       "strains": ["E3"], "discriminator": "Referrer is pricing page"}


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.delenv(llm.MODEL_ENV, raising=False)
    monkeypatch.delenv(llm.EFFORT_ENV, raising=False)
    monkeypatch.delenv(llm.TIMEOUT_ENV, raising=False)


def test_model_precedence(monkeypatch):
    assert llm.resolve_model() == llm.DEFAULT_MODEL == "anthropic/claude-opus-5-5"
    monkeypatch.setenv(llm.MODEL_ENV, "openai/gpt-x")
    assert llm.resolve_model() == "openai/gpt-x"
    assert llm.resolve_model("ollama/llama3.1") == "ollama/llama3.1"


def test_model_writes_all_three_when_none_supplied(monkeypatch):
    monkeypatch.setattr(llm, "_call_model", answers(reply(M_A, M_B, M_C)))
    r = llm.enrich(analyze(doc(interps=[])), model="any/model")
    assert [(i.id, i.origin) for i in r.interpretations] == [("M1", "model"), ("M2", "model"), ("M3", "model")]
    assert r.model == "any/model"
    assert "PREMATURE_CONVERGENCE" not in [f.rule_id for f in r.findings]
    assert r.prompts == []


def test_model_completes_set_and_never_edits_researcher_readings(monkeypatch):
    seen = {}

    def fake(prompt, model, effort, t=None):
        seen["prompt"] = prompt
        # A hostile reply: tries to reuse the researcher's id and add extras.
        return reply({**M_A, "id": "I1"}, M_B, M_C), USAGE, effort

    monkeypatch.setattr(llm, "_call_model", fake)
    base = analyze(doc(interps=good_interps()[:1]))
    before = base.to_dict()
    r = llm.enrich(base, model="any/model")
    assert base.to_dict() == before
    assert r.interpretations[0] == base.interpretations[0]
    assert [(i.id, i.origin) for i in r.interpretations] == [
        ("I1", "researcher"), ("M1", "model"), ("M2", "model")]
    assert "Write 2 more interpretations" in seen["prompt"]
    assert "do not restate, edit or improve them" in seen["prompt"]


def test_model_not_called_when_set_complete(monkeypatch):
    def boom(prompt, model, effort, t=None):
        raise AssertionError("should not be called")

    monkeypatch.setattr(llm, "_call_model", boom)
    r = llm.enrich(analyze(doc()))
    assert r.model is None
    assert "model not called" in r.model_note


def test_model_confidence_and_rank_dropped(monkeypatch):
    monkeypatch.setattr(llm, "_call_model", answers(reply(M_A, M_B, M_C)))
    d = repr(llm.enrich(analyze(doc(interps=[])), model="x").to_dict())
    assert "confidence" not in d and "'rank'" not in d


def test_model_readings_are_verified_by_engine(monkeypatch):
    bad = {**M_B, "supports": ["E42"]}
    monkeypatch.setattr(llm, "_call_model", answers(reply(M_A, bad, M_C)))
    r = llm.enrich(analyze(doc(interps=[])), model="x")
    assert ("UNANCHORED", "M2") in [(f.rule_id, f.location) for f in r.findings]
    assert {c.interpretation_id: c.status for c in r.checks}["M2"] == "unanchored"


def test_prompt_forbids_personas_invention_and_verdicts():
    p = llm.build_prompt(analyze(doc(interps=[])), 3)
    for phrase in ("not personas", "Never invent evidence", "Do not say which interpretation is true",
                   "No confidence"):
        assert phrase in p


def test_model_call_failure_names_the_error_and_equals_no_llm(monkeypatch):
    def down(p, m, e, t=None):
        raise RuntimeError("backend down")

    monkeypatch.setattr(llm, "_call_model", down)
    base = analyze(doc(interps=good_interps()[:1]))
    r = llm.enrich(base, model="any/model")
    got, want = r.to_dict(), base.to_dict()
    assert got.pop("model_note") == "model call failed (any/model): RuntimeError: backend down"
    want.pop("model_note")
    assert got == want


@pytest.mark.parametrize("text", [
    "I cannot help with that.",
    '{"interpretations": "nope"}',
    reply({"statement": ""}),
    '{"interpretations": [',
])
def test_unusable_reply_is_named_and_otherwise_equals_no_llm(monkeypatch, text):
    monkeypatch.setattr(llm, "_call_model", answers(text))
    base = analyze(doc(interps=good_interps()[:1]))
    r = llm.enrich(base, model="any/model")
    got, want = r.to_dict(), base.to_dict()
    assert got.pop("model_note").startswith("model reply unusable (any/model): ")
    assert got.pop("usage") == USAGE and got.pop("effort") == "medium"
    for k in ("model_note", "usage", "effort"):
        want.pop(k)
    assert got == want


def test_secrets_in_errors_are_redacted(monkeypatch):
    def leaky(p, m, e, t=None):
        raise RuntimeError("bad key sk-ant-abcdefghijklmnop and AIzaSyA1234567890123456789012\nsecond line")

    monkeypatch.setattr(llm, "_call_model", leaky)
    note = llm.enrich(analyze(doc(interps=[])), model="x").model_note
    assert "sk-ant" not in note and "AIza" not in note and note.count("[redacted]") == 2
    assert "\n" not in note


def test_effort_precedence(monkeypatch):
    assert llm.resolve_effort() == llm.DEFAULT_EFFORT == "medium"
    monkeypatch.setenv(llm.EFFORT_ENV, "low")
    assert llm.resolve_effort() == "low"
    assert llm.resolve_effort("max") == "max"
    monkeypatch.setenv(llm.EFFORT_ENV, "extreme")
    with pytest.raises(ValueError, match="CPR_LLM_EFFORT"):
        llm.resolve_effort()


class FakeResp(dict):
    pass


def fake_litellm(monkeypatch, supports, content=None, refusal=None):
    import litellm

    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        return {"choices": [{"message": {"content": content, "refusal": refusal}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 400,
                          "completion_tokens_details": {"reasoning_tokens": 250}}}

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(litellm, "supports_reasoning", lambda model: supports)
    return calls


@pytest.mark.parametrize("supports, sent", [(True, "medium"), (False, None)])
def test_effort_sent_only_to_reasoning_models_and_no_sampling_params(monkeypatch, supports, sent):
    calls = fake_litellm(monkeypatch, supports, content=reply(M_A, M_B, M_C))
    r = llm.enrich(analyze(doc(interps=[])), model="p/m", effort="medium")
    (kwargs,) = calls
    assert kwargs.get("reasoning_effort") == sent
    assert not {"temperature", "top_p", "top_k"} & set(kwargs)
    assert kwargs.get("max_tokens", 32000) >= 32000
    assert r.effort == sent


def test_supports_reasoning_error_means_effort_not_sent(monkeypatch):
    import litellm

    calls = fake_litellm(monkeypatch, True, content=reply(M_A, M_B, M_C))
    monkeypatch.setattr(litellm, "supports_reasoning", lambda model: (_ for _ in ()).throw(KeyError(model)))
    llm.enrich(analyze(doc(interps=[])), model="p/m")
    assert "reasoning_effort" not in calls[0]


def test_reasoning_tokens_reach_the_export(monkeypatch):
    from synthesis_deliberator.io import render_text, report_from_export, to_export

    fake_litellm(monkeypatch, True, content=reply(M_A, M_B, M_C))
    r = llm.enrich(analyze(doc(interps=[])), model="p/m")
    exp = to_export(r)
    assert exp["report"]["effort"] == "medium"
    assert exp["report"]["usage"] == {"calls": 1, "input_tokens": 100, "output_tokens": 400, "reasoning_tokens": 250}
    assert report_from_export(json.loads(json.dumps(exp))).usage == exp["report"]["usage"]
    assert "Reasoning effort: medium; tokens: input 100, output 400, reasoning 250" in render_text(r)


def test_refusal_is_named(monkeypatch):
    fake_litellm(monkeypatch, True, content=None, refusal="declined: reasoning_extraction")
    r = llm.enrich(analyze(doc(interps=[])), model="p/m")
    assert r.model_note == "model returned no content (p/m): declined: reasoning_extraction"
    assert r.interpretations == []


# Hard wall-clock limit per model call -------------------------------------------------------
def slow_litellm(monkeypatch, seconds=5.0):
    """A litellm.completion that stalls for `seconds`; returns the kwargs it was called with."""
    import time

    import litellm

    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        time.sleep(seconds)
        return {"choices": [{"message": {"content": reply(M_A, M_B, M_C)}}]}

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(litellm, "supports_reasoning", lambda model: True)
    return calls


def test_timeout_precedence_and_validation(monkeypatch):
    assert llm.resolve_timeout() == llm.DEFAULT_TIMEOUT == 300
    monkeypatch.setenv(llm.TIMEOUT_ENV, "45")
    assert llm.resolve_timeout() == 45 and llm.resolve_timeout(10) == 10
    for bad in ("soon", "0", "-3"):
        monkeypatch.setenv(llm.TIMEOUT_ENV, bad)
        with pytest.raises(ValueError, match="CPR_LLM_TIMEOUT"):
            llm.resolve_timeout()
    with pytest.raises(ValueError):
        llm.resolve_timeout(0)


def test_stalled_call_is_cut_at_the_wall_clock_and_the_rule_result_stands(monkeypatch):
    import time

    calls = slow_litellm(monkeypatch, seconds=5.0)
    base = analyze(doc(interps=good_interps()[:1]))
    t0 = time.monotonic()
    r = llm.enrich(base, model="p/m", timeout=0.3)
    assert time.monotonic() - t0 < 2
    got, want = r.to_dict(), base.to_dict()
    assert got.pop("model_note").startswith("model call failed (p/m): CallTimeout: no reply within 0.3 s")
    want.pop("model_note")
    assert got == want
    assert calls[0]["timeout"] == 0.3  # litellm's own read timeout is set too


def test_time_limit_works_off_the_main_thread(monkeypatch):
    # Streamlit runs the script in a worker thread, where signal-based limits cannot work.
    import threading

    slow_litellm(monkeypatch, seconds=5.0)
    box = {}
    t = threading.Thread(target=lambda: box.update(r=llm.enrich(analyze(doc(interps=[])), model="p/m", timeout=0.3)))
    t.start()
    t.join(3)
    assert not t.is_alive() and "CallTimeout" in box["r"].model_note


def test_default_timeout_reaches_litellm(monkeypatch):
    calls = fake_litellm(monkeypatch, True, content=reply(M_A, M_B, M_C))
    llm.enrich(analyze(doc(interps=[])), model="p/m")
    assert calls[0]["timeout"] == llm.DEFAULT_TIMEOUT
