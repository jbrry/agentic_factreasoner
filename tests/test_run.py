import json

from agentic_factreasoner import run
from agentic_factreasoner.config import Settings
from agentic_factreasoner.data import Answer, GoldAtom
from agentic_factreasoner.ledger import current


def _answers(n=3):
    return [Answer(id=f"{i}-original", pair=i, side="original", question="Q", text="A",
                   atoms=[GoldAtom(id="a0", text="x", label="S")], corruption_type="none") for i in range(n)]


def _ok(answer):
    current().event("did", id=answer.id)
    return {"evidence": {"a0": []}, "results": {"predictions": {"a0": "S"}}}


def _rows(path):
    return [json.loads(line) for line in open(path)]


def test_writes_one_valid_row_per_answer(tmp_path):
    out = tmp_path / "P-r1.jsonl"
    run.run_rows("P", 1, _answers(), _ok, str(out), sleep=lambda s: None)
    rows = _rows(out)
    assert sorted(r["id"] for r in rows) == ["0-original", "1-original", "2-original"]
    r = rows[0]
    assert r["valid"] and r["attempts"] == 1 and r["system"] == "P" and r["repeat"] == 1
    assert r["results"]["predictions"] == {"a0": "S"} and any(e["type"] == "did" for e in r["events"])
    assert r["events"][0]["answer"] == r["id"]


def test_resume_skips_valid_rows(tmp_path):
    out = tmp_path / "P-r1.jsonl"
    run.run_rows("P", 1, _answers(2), _ok, str(out), sleep=lambda s: None)
    seen = []
    run.run_rows("P", 1, _answers(3), lambda a: seen.append(a.id) or _ok(a), str(out), sleep=lambda s: None)
    assert seen == ["2-original"] and len(_rows(out)) == 3


def test_failing_answer_written_invalid_after_retries(tmp_path):
    out = tmp_path / "A-r1.jsonl"

    def boom(answer):
        raise RuntimeError("granite down")

    run.run_rows("A", 1, _answers(1), boom, str(out), max_attempts=3, sleep=lambda s: None)
    (r,) = _rows(out)
    assert r["valid"] is False and r["attempts"] == 3 and "granite down" in r["error"]


def test_fr_infra_fallback_makes_row_invalid_then_retries(tmp_path):
    import fact_reasoner.telemetry as frt

    run.install_fr_fallback_hook()
    out = tmp_path / "P-r1.jsonl"
    calls = []

    def flaky(answer):
        calls.append(1)
        if len(calls) == 1:
            frt.count_fallback("nli", "generation_error")
        frt.count_fallback("nli", "parse_error")  # not an infrastructure failure
        return _ok(answer)

    run.run_rows("P", 1, _answers(1), flaky, str(out), sleep=lambda s: None)
    (r,) = _rows(out)
    assert r["valid"] and r["attempts"] == 2 and r["fallbacks"] == {"nli:parse_error": 1}


def test_meta_has_no_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("SERPER_API_KEY", "sekret-123")
    path = tmp_path / "P-r1.meta.json"
    run.write_meta(str(path), Settings(), {"system": "P"})
    text = path.read_text()
    assert "sekret-123" not in text and json.loads(text)["settings"]["nli_prompt"] == "label_only"


def test_fatal_error_stops_the_run_without_writing_rows(tmp_path):
    import pytest

    from agentic_factreasoner.executor import FatalRunError

    out = tmp_path / "A-r1.jsonl"
    calls = []

    def no_credits(answer):
        calls.append(answer.id)
        raise FatalRunError("Serper refused the request")

    with pytest.raises(FatalRunError):
        run.run_rows("A", 1, _answers(3), no_credits, str(out), concurrency=1, sleep=lambda s: None)
    # The worker may already have picked up the next answer before the cancel lands;
    # what matters is that the run stops early and writes nothing.
    assert calls[0] == "0-original" and len(calls) < 3
    assert not out.exists() or out.read_text() == ""
