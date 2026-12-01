import json

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from agentic_factreasoner import agent
from agentic_factreasoner.config import Settings
from agentic_factreasoner.data import Answer, GoldAtom, agent_view
from agentic_factreasoner.executor import Hit
from agentic_factreasoner.ledger import Ledger, active


class FakeExecutor:
    def __init__(self, hits_per_search=5):
        self.n = hits_per_search
        self.searched = []

    def write_query(self, atom_text, guidance=None):
        return f"wq:{atom_text}" + (f"|{guidance}" if guidance else "")

    def search(self, query, atom_id, query_index, atom_text=None):
        from agentic_factreasoner.ledger import current

        if current():
            current().event("fake_search", query=query)
        self.searched.append(query)
        return [Hit(id=f"{atom_id}:q{query_index}:h{i}", query=query, rank=i, title=f"t{i}",
                    link=f"https://site{i}.org/{query_index}", snippet="s", text="body") for i in range(self.n)]

    def assess(self, atom_text, hits):
        return [{"hit_id": h.id, "relevant": True, "relevance": 0.9, "summary": "ok"} for h in hits]


def scripted(*calls, seen=None):
    """A controller that makes the given tool calls in order (one per model request)."""
    it = iter(calls)

    def fn(messages, info):
        if seen is not None:
            seen.append(json.dumps([m.model_dump(mode="json") if hasattr(m, "model_dump") else str(m) for m in messages], default=str))
        step = next(it)
        if isinstance(step, str):
            return ModelResponse(parts=[TextPart(step)])
        name, args = step
        return ModelResponse(parts=[ToolCallPart(name, args)])

    return FunctionModel(fn)


ATOM = {"id": "a0", "text": "The study used 142 FIA subplots."}
VIEW = {"question": "Q?", "text": "Answer text.", "atoms": [ATOM]}


def run(model, ex=None):
    return agent.run_atom(lambda: model, ex or FakeExecutor(), VIEW, ATOM)


def test_happy_path_accepts_query():
    r, hits = run(scripted(("write_query", {}), ("search", {"query": "wq:The study used 142 FIA subplots."}),
                           ("finish", {"evidence_ids": ["a0:q0:h0", "a0:q0:h1"], "reason": "good"})))
    assert r.fallback is None and r.evidence_ids == ["a0:q0:h0", "a0:q0:h1"]
    assert [q["outcome"] for q in r.queries] == ["accepted"] and r.queries[0]["origin"] == "write_query"
    assert [h.id for h in hits] == ["a0:q0:h0", "a0:q0:h1"]


def test_rewrite_then_accept():
    r, _ = run(scripted(("search", {"query": "too generic"}), ("search", {"query": "FIA subplots Connecticut 2025"}),
                        ("finish", {"evidence_ids": ["a0:q1:h0"], "reason": "second is specific"})))
    assert [q["outcome"] for q in r.queries] == ["rewritten", "accepted"]
    assert [q["origin"] for q in r.queries] == ["controller", "controller"]
    assert r.pool_size == 10


def test_fourth_search_refused():
    ex = FakeExecutor()
    r, _ = run(scripted(*[("search", {"query": f"q{i}"}) for i in range(4)],
                        ("finish", {"evidence_ids": ["a0:q2:h0"], "reason": "x"})), ex)
    assert len(r.queries) == 3 and ex.searched == ["q0", "q1", "q2"]
    assert r.fallback is None


def test_tool_call_budget_falls_back():
    r, hits = run(scripted(*[("write_query", {}) for _ in range(13)], ("finish", {"evidence_ids": [], "reason": "x"})))
    assert r.fallback == "budget_exhausted" and r.evidence_ids == [] and hits == []


def test_text_answer_without_finish_is_controller_error():
    r, hits = run(scripted(*["The atom is true."] * 5))
    assert r.fallback == "controller_error" and hits == []


def test_finish_unknown_and_excess_ids():
    r, hits = run(scripted(("search", {"query": "q"}),
                           ("finish", {"evidence_ids": ["nope", "a0:q0:h0", "a0:q0:h1", "a0:q0:h2", "a0:q0:h3", "a0:q0:h4"], "reason": "x"})))
    assert r.evidence_ids == ["a0:q0:h0", "a0:q0:h1", "a0:q0:h2"] and len(hits) == 3
    r2, hits2 = run(scripted(("search", {"query": "q"}), ("finish", {"evidence_ids": ["nope"], "reason": "x"})))
    assert r2.fallback == "no_usable_evidence" and hits2 == []


def test_query_outcomes():
    qs = [{"hit_ids": ["a"]}, {"hit_ids": ["b"]}, {"hit_ids": ["c"]}]
    assert agent.query_outcomes(qs, ["b"]) == ["rewritten", "accepted", "discarded"]
    assert agent.query_outcomes(qs, []) == ["rewritten", "rewritten", "discarded"]


def test_tool_events_reach_ledger():
    led = Ledger()
    with active(led), led.scope(answer="x"):
        run(scripted(("search", {"query": "q"}), ("finish", {"evidence_ids": ["a0:q0:h0"], "reason": "x"})))
    assert any(e["type"] == "fake_search" and e.get("atom") == "a0" for e in led.events)


def test_view_has_no_labels():
    raw = json.loads(open(Settings().data_path).readline())
    answer = Answer(id="0-corrupted", pair=0, side="corrupted", question=raw["question"],
                    text=raw["corrupted"]["long_form_answer"],
                    atoms=[GoldAtom(**a) for a in raw["corrupted"]["atoms"]], corruption_type=raw["corruption_type"])
    view = agent_view(answer)
    seen = []
    agent.run_atom(lambda: scripted(("finish", {"evidence_ids": [], "reason": "x"}), seen=seen), FakeExecutor(), view, view["atoms"][0])
    sent = "".join(seen)
    assert raw["corruption_type"] not in sent and raw["domain_knowledge"][:60] not in sent
    assert '"label"' not in sent


def test_text_finish_naming_hit_ids_is_accepted():
    r, hits = run(scripted(("search", {"query": "q"}),
                           "**Evidence IDs**\n- `a0:q0:h1`\n- `a0:q0:h3`\n\n**Reason**: both name the subplots."))
    assert r.fallback is None and r.finish_mode == "text"
    assert r.evidence_ids == ["a0:q0:h1", "a0:q0:h3"] and len(hits) == 2


def test_tool_finish_records_mode():
    r, _ = run(scripted(("search", {"query": "q"}), ("finish", {"evidence_ids": ["a0:q0:h0"], "reason": "x"})))
    assert r.finish_mode == "tool"


def test_bad_tool_names_are_retried_not_fatal():
    r, _ = run(scripted(("assess_hits<|channel|>analysis", {"hit_ids": []}), ("open_url", {"url": "x"}),
                        ("search", {"query": "q"}), ("open_url", {"url": "y"}),
                        ("finish", {"evidence_ids": ["a0:q0:h0"], "reason": "x"})))
    assert r.fallback is None and r.evidence_ids == ["a0:q0:h0"]


def test_search_preview_leads_with_snippet():
    ex = FakeExecutor()
    seen = []
    run(scripted(("search", {"query": "q"}), ("finish", {"evidence_ids": ["a0:q0:h0"], "reason": "x"}), seen=seen), ex)
    assert '\\"snippet\\": \\"s\\"' in seen[-1] or '"snippet": "s"' in seen[-1]


def test_executor_failure_is_not_a_controller_fallback():
    import pytest

    class Broken(FakeExecutor):
        def search(self, query, atom_id, query_index, atom_text=None):
            raise ConnectionError("serper down")

    with pytest.raises(agent.ExecutorError):
        run(scripted(("search", {"query": "q"}), ("finish", {"evidence_ids": [], "reason": "x"})), Broken())


def test_controller_connection_error_is_infra_not_fallback():
    import pytest
    from pydantic_ai.exceptions import ModelAPIError

    def fn(messages, info):
        raise ModelAPIError("openai/gpt-oss-20b", "Connection error.")

    with pytest.raises(agent.ExecutorError):
        agent.run_atom(lambda: FunctionModel(fn), FakeExecutor(), VIEW, ATOM)


def test_controller_http_400_is_a_controller_fallback():
    from pydantic_ai.exceptions import ModelHTTPError

    def fn(messages, info):
        raise ModelHTTPError(400, "openai/gpt-oss-20b", {"error": "bad tool call"})

    r, hits = agent.run_atom(lambda: FunctionModel(fn), FakeExecutor(), VIEW, ATOM)
    assert r.fallback == "controller_error" and hits == []


def test_controller_client_rides_out_port_forward_restarts():
    model = agent.controller_model_factory(Settings())()
    client = model.client
    assert client.max_retries >= 8 and client.timeout == agent.CONTROLLER_TIMEOUT_S


def test_controller_makes_one_tool_call_per_turn():
    ag = agent.build_agent(scripted(("finish", {"evidence_ids": [], "reason": "x"})), Settings())
    assert ag.model_settings["parallel_tool_calls"] is False


def test_harmony_suffix_in_tool_names_is_repaired_and_counted():
    led = Ledger()
    leaks = [("search<|channel|>commentary", {"query": f"q{i}"}) for i in range(3)]
    with active(led):
        r, hits = run(scripted(*leaks, ("assess_hits<|channel|>analysis", {"hit_ids": ["a0:q0:h0"]}),
                               ("finish<|constrain|>json", {"evidence_ids": ["a0:q0:h0"], "reason": "x"})))
    assert r.fallback is None and r.evidence_ids == ["a0:q0:h0"] and len(r.queries) == 3
    assert r.tool_name_repairs == 5
    assert sum(e["type"] == "tool_name_repaired" for e in led.events) == 5


def test_fatal_run_error_is_not_swallowed_by_the_agent():
    import pytest

    from agentic_factreasoner.executor import FatalRunError

    class NoCredits(FakeExecutor):
        def search(self, query, atom_id, query_index, atom_text=None):
            raise FatalRunError("Serper refused the request")

    with pytest.raises(FatalRunError):
        run(scripted(("search", {"query": "q"}), ("finish", {"evidence_ids": [], "reason": "x"})), NoCredits())


def test_nemotron_controller_thinks_via_chat_template():
    s = Settings(controller_model="nemotron-3.5-lightning")
    ms = agent.build_agent(scripted(("finish", {"evidence_ids": [], "reason": "x"})), s).model_settings
    assert ms["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
    assert "openai_reasoning_effort" not in ms and ms["parallel_tool_calls"] is False


def test_gpt_oss_controller_keeps_reasoning_effort():
    s = Settings(controller_model="openai/gpt-oss-20b")
    ms = agent.build_agent(scripted(("finish", {"evidence_ids": [], "reason": "x"})), s).model_settings
    assert ms["openai_reasoning_effort"] == "medium" and "extra_body" not in ms
