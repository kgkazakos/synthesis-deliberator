import json

import pytest
from click.testing import CliRunner

from synthesis_deliberator.cli import main
from synthesis_deliberator.models import AI_PARADIGM, EXPORT_SCHEMA

from test_engine import doc, good_evidence, good_interps


@pytest.fixture
def full(tmp_path):
    p = tmp_path / "full.json"
    p.write_text(json.dumps(doc()))
    return p


@pytest.fixture
def partial(tmp_path):
    p = tmp_path / "partial.json"
    p.write_text(json.dumps(doc(interps=good_interps()[:1])))
    return p


def invoke(*args):
    try:  # click < 8.2 mixes stderr into output unless told not to; 8.2 always separates
        runner = CliRunner(mix_stderr=False)
    except TypeError:
        runner = CliRunner()
    return runner.invoke(main, [str(a) for a in args])


def test_paradigm_command():
    r = invoke("paradigm")
    assert r.exit_code == 0
    assert AI_PARADIGM in r.output


def test_version():
    assert invoke("--version").exit_code == 0


def test_run_no_llm_json_is_valid_and_versioned(full):
    r = invoke("run", full, "--no-llm", "--format", "json")
    assert r.exit_code == 0, r.output
    payload = json.loads(r.output)
    assert payload["schema"] == EXPORT_SCHEMA
    assert payload["report"]["model"] is None
    assert "_cpr_synthetic" not in payload


def test_run_text(partial):
    r = invoke("run", partial, "--no-llm")
    assert r.exit_code == 0
    assert "PREMATURE_CONVERGENCE" in r.output
    assert "Deliberation prompts" in r.output


def test_threshold_options_change_findings(tmp_path):
    p = tmp_path / "thin.json"
    p.write_text(json.dumps(doc(evidence=good_evidence()[:5])))
    assert "THIN_EVIDENCE" in invoke("run", p, "--no-llm").output
    assert "THIN_EVIDENCE" not in invoke("run", p, "--no-llm", "--min-evidence", "5").output


def test_threshold_options_are_documented_with_defaults():
    help_text = invoke("run", "--help").output
    for opt, default in (("--min-evidence", "6"), ("--dominance", "0.5"),
                         ("--overlap-support", "0.7"), ("--overlap-statement", "0.6")):
        assert opt in help_text
        assert f"default: {default}" in help_text


def test_export_to_file(full, tmp_path):
    out = tmp_path / "out.json"
    r = invoke("export", full, "--no-llm", "-o", out)
    assert r.exit_code == 0
    assert json.loads(out.read_text())["schema"] == EXPORT_SCHEMA


def test_matrix_on_input_and_export(full, tmp_path):
    r = invoke("matrix", full)
    assert r.exit_code == 0
    assert r.output.splitlines()[0].split()[:4] == ["evidence", "I1", "I2", "I3"]
    out = tmp_path / "out.json"
    invoke("export", full, "--no-llm", "-o", out)
    assert invoke("matrix", out).output == r.output


def test_settle_writes_new_export_and_never_touches_source(full, tmp_path):
    before = full.read_bytes()
    out = tmp_path / "settled.json"
    r = invoke("settle", full, "--choose", "I1", "--rationale", "Permissions came up most",
               "--settled-at", "2026-11-01T00:00:00+00:00", "-o", out)
    assert r.exit_code == 0
    assert full.read_bytes() == before
    data = json.loads(out.read_text())
    assert data["schema"] == EXPORT_SCHEMA
    assert data["report"]["settlement"] == {"chosen": "I1", "rationale": "Permissions came up most",
                                            "settled_at": "2026-11-01T00:00:00+00:00"}
    assert "UNADDRESSED_STRAIN" in r.stderr


def test_settle_refuses_to_overwrite_source(full):
    before = full.read_bytes()
    r = invoke("settle", full, "--choose", "open", "--rationale", "x", "-o", full)
    assert r.exit_code != 0
    assert full.read_bytes() == before


def test_settle_on_export_keeps_its_interpretations(full, tmp_path):
    exp = tmp_path / "exp.json"
    invoke("export", full, "--no-llm", "-o", exp)
    r = invoke("settle", exp, "--choose", "open", "--rationale", "need funnel data")
    assert r.exit_code == 0
    report = json.loads(r.stdout)["report"]
    assert [i["id"] for i in report["interpretations"]] == ["I1", "I2", "I3"]
    assert report["settlement"]["chosen"] == "open"


def test_settle_rejects_unknown_id(full):
    r = invoke("settle", full, "--choose", "I9", "--rationale", "x")
    assert r.exit_code != 0
    assert "I9" in r.stderr


def test_bad_input_is_a_clean_error(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"evidence": "nope"}))
    r = invoke("run", p, "--no-llm")
    assert r.exit_code != 0
    assert "Traceback" not in r.output


def test_run_with_model_down_degrades_visibly(partial, monkeypatch):
    from synthesis_deliberator import llm

    def boom(prompt, model, effort, t=None):
        raise RuntimeError("down")

    monkeypatch.setattr(llm, "_call_model", boom)
    r = invoke("run", partial, "--model", "any/model")
    assert r.exit_code == 0
    assert "model call failed (any/model): RuntimeError: down" in r.output


def test_model_failure_note_goes_to_stderr(partial, monkeypatch):
    from synthesis_deliberator import llm

    def down(p, m, e, t=None):
        raise RuntimeError("backend down")

    monkeypatch.setattr(llm, "_call_model", down)
    r = invoke("run", partial, "--model", "p/m", "--format", "json")
    assert r.exit_code == 0
    assert "model call failed (p/m): RuntimeError: backend down" in r.stderr
    assert json.loads(r.stdout)["report"]["model_note"].startswith("model call failed")


def test_effort_flag_reaches_the_model(partial, monkeypatch):
    from synthesis_deliberator import llm

    seen = {}

    def fake(p, m, e, t=None):
        seen["effort"] = e
        raise RuntimeError("stop here")

    monkeypatch.setattr(llm, "_call_model", fake)
    invoke("run", partial, "--effort", "low")
    assert seen["effort"] == "low"
    assert invoke("run", partial, "--effort", "huge").exit_code != 0


def test_invalid_effort_env_is_a_clear_error(partial, monkeypatch):
    monkeypatch.setenv("CPR_LLM_EFFORT", "huge")
    r = invoke("run", partial)
    assert r.exit_code != 0
    assert "CPR_LLM_EFFORT" in r.output + r.stderr


def test_timeout_flag_cuts_a_stalled_call(partial, monkeypatch):
    import time

    import litellm

    def stall(**kwargs):
        time.sleep(5)

    monkeypatch.delenv("CPR_LLM_TIMEOUT", raising=False)
    monkeypatch.setattr(litellm, "completion", stall)
    monkeypatch.setattr(litellm, "supports_reasoning", lambda model: True)
    t0 = time.monotonic()
    r = invoke("run", partial, "--model", "p/m", "--timeout", "0.3", "--format", "json")
    assert time.monotonic() - t0 < 2
    assert r.exit_code == 0
    assert "model call failed (p/m): CallTimeout: no reply within 0.3 s" in r.stderr
    assert "CallTimeout: no reply within 0.3 s" in json.loads(r.stdout)["report"]["model_note"]
    assert invoke("run", partial, "--timeout", "0").exit_code != 0


def test_timeout_flag_reaches_the_model(partial, monkeypatch):
    from synthesis_deliberator import llm

    seen = {}

    def fake(p, m, e, t=None):
        seen["timeout"] = t
        raise RuntimeError("stop here")

    monkeypatch.setattr(llm, "_call_model", fake)
    invoke("export", partial, "--timeout", "120")
    assert seen["timeout"] == 120


def test_invalid_timeout_env_is_a_clear_error(partial, monkeypatch):
    monkeypatch.setenv("CPR_LLM_TIMEOUT", "soon")
    r = invoke("run", partial)
    assert r.exit_code != 0
    assert "CPR_LLM_TIMEOUT" in r.output + r.stderr
