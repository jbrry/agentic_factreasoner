import json

import pytest

from agentic_factreasoner import report


def _row(system, repeat, aid, preds, gold, valid=True, atom_runs=None, links=None, usage=None, wall=10.0):
    return {
        "system": system, "repeat": repeat, "id": aid, "side": aid.split("-")[1], "corruption_type": "numeric",
        "valid": valid, "wall_seconds": wall, "usage": usage or [], "timings": [],
        "evidence_links": links or {k: [] for k in gold},
        "results": {
            "predictions": preds, "references": gold,
            "factuality_score_per_atom": [{k: {"score": 0.9 if v == "S" else 0.1, "support": v}} for k, v in preds.items()],
        },
        **({"atom_runs": atom_runs} if atom_runs is not None else {}),
    }


GOLD = {"a0": "S", "a1": "NS"}


def test_quality_mean_sd_over_repeats():
    runs = {
        ("P", 1): [_row("P", 1, "0-original", {"a0": "S", "a1": "NS"}, GOLD)],   # all right
        ("P", 2): [_row("P", 2, "0-original", {"a0": "S", "a1": "S"}, GOLD)],    # misses the NS
    }
    q = report.quality(runs, {"0-original"})
    assert q["P"]["runs"][0]["accuracy"] == 1.0 and q["P"]["runs"][1]["accuracy"] == 0.5
    assert q["P"]["mean"]["accuracy"] == pytest.approx(0.75)
    assert q["P"]["sd"]["accuracy"] == pytest.approx(0.3535, abs=1e-3)


def test_invalid_answer_dropped_from_both_systems():
    runs = {
        ("P", 1): [_row("P", 1, "0-original", {"a0": "S", "a1": "NS"}, GOLD), _row("P", 1, "1-original", {"a0": "S", "a1": "NS"}, GOLD)],
        ("A", 1): [_row("A", 1, "0-original", {"a0": "S", "a1": "NS"}, GOLD), _row("A", 1, "1-original", {}, GOLD, valid=False)],
    }
    assert report.common_valid_ids(runs) == {"0-original"}


def test_exclude_fallback_atoms():
    ar = [{"atom_id": "a0", "fallback": None, "queries": []}, {"atom_id": "a1", "fallback": "budget_exhausted", "queries": []}]
    runs = {("A", 1): [_row("A", 1, "0-original", {"a0": "S", "a1": "S"}, GOLD, atom_runs=ar)]}
    assert report.quality(runs, {"0-original"})["A"]["runs"][0]["atoms"] == 2
    assert report.quality(runs, {"0-original"}, exclude_fallback_atoms=True)["A"]["runs"][0]["atoms"] == 1


def test_query_outcome_rates():
    ar = [
        {"atom_id": "a0", "fallback": None, "finish_mode": "tool", "tool_calls": 4, "pool_size": 10, "assessed": [{}, {}],
         "queries": [{"outcome": "rewritten", "origin": "controller"}, {"outcome": "accepted", "origin": "write_query"}]},
        {"atom_id": "a1", "fallback": "controller_error", "finish_mode": None, "tool_calls": 2, "pool_size": 5, "assessed": [],
         "queries": [{"outcome": "discarded", "origin": "controller"}]},
    ]
    runs = {("A", 1): [_row("A", 1, "0-original", {"a0": "S", "a1": "S"}, GOLD, atom_runs=ar)]}
    b = report.behaviour(runs, {"0-original"})["A"]["mean"]
    assert b["queries_per_atom"] == 1.5
    assert b["accepted_rate"] == pytest.approx(1 / 3) and b["rewritten_rate"] == pytest.approx(1 / 3)
    assert b["fallback_rate"] == 0.5 and b["fallback:controller_error"] == 0.5


def test_missing_prediction_raises():
    runs = {("P", 1): [_row("P", 1, "0-original", {"a0": "S"}, GOLD)]}
    with pytest.raises(ValueError, match="a1"):
        report.quality(runs, {"0-original"})


def test_cost_tokens_by_role():
    usage = [{"prompt_tokens": 100, "completion_tokens": 10, "role": "controller", "step": "controller"},
             {"prompt_tokens": 50, "completion_tokens": 5, "role": "executor", "step": "nli"}]
    runs = {("A", 1): [_row("A", 1, "0-original", {"a0": "S", "a1": "NS"}, GOLD, usage=usage, wall=30.0)]}
    c = report.cost(runs, {"0-original"})["A"]["mean"]
    assert c["tokens_per_answer:controller"] == 110 and c["tokens_per_answer:executor"] == 55
    assert c["wall_seconds_per_answer"] == 30.0


def test_render_and_load(tmp_path):
    rows = [_row("P", 1, "0-original", {"a0": "S", "a1": "NS"}, GOLD)]
    (tmp_path / "P-r1.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    runs = report.load_runs(str(tmp_path))
    assert list(runs) == [("P", 1)]
    md = report.render(runs)
    assert "macro_F1" in md and "| P |" in md


def test_behaviour_reports_fr_fallbacks_per_answer():
    rows = [_row("P", 1, "0-original", {"a0": "S", "a1": "NS"}, GOLD), _row("P", 1, "1-original", {"a0": "S", "a1": "NS"}, GOLD)]
    rows[0]["fallbacks"] = {"nli:parse_error": 4}
    b = report.behaviour({("P", 1): rows}, {"0-original", "1-original"})["P"]["mean"]
    assert b["fr_fallback:nli:parse_error"] == 2.0


def test_missing_count_keys_count_as_zero_across_repeats():
    rows1 = [_row("P", 1, "0-original", {"a0": "S", "a1": "NS"}, GOLD)]
    rows2 = [_row("P", 2, "0-original", {"a0": "S", "a1": "NS"}, GOLD)]
    rows1[0]["fallbacks"] = {"nli:parse_error": 3}
    b = report.behaviour({("P", 1): rows1, ("P", 2): rows2}, {"0-original"})["P"]
    assert b["mean"]["fr_fallback:nli:parse_error"] == 1.5
    assert b["sd"]["fr_fallback:nli:parse_error"] == pytest.approx(2.1213, abs=1e-3)


def test_step_seconds_are_labelled_as_summed_thread_time():
    row = _row("A", 1, "0-original", {"a0": "S", "a1": "NS"}, GOLD, wall=30.0)
    row["timings"] = [{"name": "search", "seconds": 40.0}, {"name": "search", "seconds": 50.0}]
    c = report.cost({("A", 1): [row]}, {"0-original"})["A"]["mean"]
    assert c["summed_step_seconds_per_answer:search"] == 90.0 and "seconds_per_answer:search" not in c
    assert c["wall_seconds_per_answer"] == 30.0


def test_query_fallback_rate_per_atom():
    row = _row("P", 1, "0-original", {"a0": "S", "a1": "NS"}, GOLD)
    row["events"] = [{"type": "query_fallback", "atom": "a0"}]
    b = report.behaviour({("P", 1): [row]}, {"0-original"})["P"]["mean"]
    assert b["query_fallback_per_atom"] == 0.5


def test_tool_name_repairs_per_atom():
    ar = [{"atom_id": "a0", "fallback": None, "queries": [], "tool_name_repairs": 3},
          {"atom_id": "a1", "fallback": None, "queries": [], "tool_name_repairs": 0}]
    runs = {("A", 1): [_row("A", 1, "0-original", {"a0": "S", "a1": "S"}, GOLD, atom_runs=ar)]}
    assert report.behaviour(runs, {"0-original"})["A"]["mean"]["tool_name_repairs_per_atom"] == 1.5
