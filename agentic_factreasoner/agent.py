"""System A: a gpt-oss controller gathers evidence for each gold atom; NLI + Merlin as in P.

Per atom the controller may write queries (via granite or itself), search Serper, have
granite assess hits, and must end with ``finish`` (its output tool). Budget breaches,
controller failures and empty finishes make the atom a fallback atom: it contributes no
passages of its own and is still scored against the answer's pool.
"""

import argparse
import contextvars
import dataclasses
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext, TextOutput, ToolOutput
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.models.wrapper import WrapperModel

from .config import K_NLI, MAX_SEARCHES, MAX_TOOL_CALLS, Settings
from .data import Answer
from .executor import FatalRunError, Hit
from .ledger import current
from .prompts import CONTROLLER_SYSTEM, atom_prompt

ATOM_WORKERS = 8
HIT_TEXT_PREVIEW = 300
# gpt-oss often leaks Harmony tokens into tool names or calls tools it was trained with
# (open_url); each costs one retry.
CONTROLLER_RETRIES = 4
CONTROLLER_TIMEOUT_S = 180
# A vLLM 500 on malformed Harmony output breaks the kubectl port-forward; the restart loop
# brings it back in ~3 s. 8 retries with backoff (~40 s) ride that out and resample.
CONTROLLER_MAX_RETRIES = 8


class Finish(BaseModel):
    evidence_ids: list[str] = Field(description=f"ids of at most {K_NLI} hits to hand to the checker")
    reason: str = Field(description="why these hits")


class AtomRun(BaseModel):
    atom_id: str
    queries: list[dict] = []
    written_queries: list[str] = []
    assessed: list[dict] = []
    evidence_ids: list[str] = []
    finish_reason: str | None = None
    finish_mode: str | None = None  # "tool" (called finish) or "text" (named hit ids in a text reply)
    fallback: str | None = None
    error: str | None = None
    tool_calls: int = 0
    pool_size: int = 0
    tool_name_repairs: int = 0  # tool names with a leaked Harmony suffix, e.g. 'search<|channel|>commentary'


class BudgetExhausted(Exception):
    pass


class ExecutorError(Exception):
    """A granite or Serper call failed: an infrastructure failure, retried at answer level."""


def _exec(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except FatalRunError:
        raise
    except Exception as e:  # noqa: BLE001
        raise ExecutorError(f"{getattr(fn, '__name__', fn)}: {type(e).__name__}: {e}") from e


@dataclass
class AtomState:
    ex: object
    atom: dict
    run: AtomRun
    hits: dict[str, Hit] = field(default_factory=dict)

    def count(self) -> None:
        self.run.tool_calls += 1
        if self.run.tool_calls > MAX_TOOL_CALLS:
            raise BudgetExhausted(f"more than {MAX_TOOL_CALLS} tool calls")


class HarmonyRepairModel(WrapperModel):
    """Strip Harmony tokens gpt-oss leaks into tool names ('search<|channel|>commentary').

    Left alone, each leak is an unknown tool to pydantic-ai and uses up one of the run's
    retries, so a formatting quirk ends the atom as controller_error. Every repair is
    reported through ``on_repair`` so it can be counted.
    """

    def __init__(self, wrapped: Model, on_repair: Callable[[str], None]):
        super().__init__(wrapped)
        self._on_repair = on_repair

    async def request(self, messages, model_settings, model_request_parameters):
        response = await super().request(messages, model_settings, model_request_parameters)
        parts = []
        for part in response.parts:
            if isinstance(part, ToolCallPart) and "<|" in part.tool_name:
                self._on_repair(part.tool_name)
                part = dataclasses.replace(part, tool_name=part.tool_name.split("<|", 1)[0])
            parts.append(part)
        return dataclasses.replace(response, parts=parts)


def query_outcomes(queries: list[dict], evidence_ids: list[str]) -> list[str]:
    chosen = set(evidence_ids)
    out = []
    for i, q in enumerate(queries):
        if chosen & set(q["hit_ids"]):
            out.append("accepted")
        elif i < len(queries) - 1:
            out.append("rewritten")
        else:
            out.append("discarded")
    return out


def _event(type_: str, **fields) -> None:
    led = current()
    if led is not None:
        led.event(type_, **fields)


def build_agent(model: Model, settings: Settings | None = None) -> Agent:
    # One tool call per turn: parallel searches would race the search budget and hit ids.
    model_settings = {"parallel_tool_calls": False}
    if settings:
        if "gpt-oss" in settings.controller_model:
            model_settings["openai_reasoning_effort"] = settings.reasoning_effort
        else:
            # Nemotron 3.5: reasoning is switched through the chat template (on = default).
            model_settings["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}
    def finish_from_text(ctx: RunContext[AtomState], text: str) -> Finish:
        """gpt-oss sometimes ends with a text reply listing hit ids instead of calling finish."""
        ids = re.findall(rf"{re.escape(ctx.deps.atom['id'])}:q\d+:h\d+", text)
        if not ids:
            raise ModelRetry("End by calling finish(evidence_ids, reason) with the ids of the hits to hand over.")
        ctx.deps.run.finish_mode = "text"
        return Finish(evidence_ids=list(dict.fromkeys(ids)), reason=text[:500])

    ag = Agent(model, deps_type=AtomState, instructions=CONTROLLER_SYSTEM,
               output_type=[ToolOutput(Finish, name="finish"), TextOutput(finish_from_text)],
               model_settings=model_settings, retries=CONTROLLER_RETRIES)

    @ag.tool
    def write_query(ctx: RunContext[AtomState], guidance: str | None = None) -> str:
        """Have the helper model propose a search query for the claim."""
        ctx.deps.count()
        q = _exec(ctx.deps.ex.write_query, ctx.deps.atom["text"], guidance=guidance)
        ctx.deps.run.written_queries.append(q)
        _event("write_query", guidance=guidance, query=q)
        return q

    @ag.tool
    def search(ctx: RunContext[AtomState], query: str) -> str:
        """Search for documents. Returns hits with ids, titles, links, snippets and a text preview."""
        st = ctx.deps
        st.count()
        if len(st.run.queries) >= MAX_SEARCHES:
            _event("search_refused", query=query)
            return f"Search budget used up ({MAX_SEARCHES} searches). Assess the hits you have or finish."
        index = len(st.run.queries)
        hits = _exec(st.ex.search, query, atom_id=st.atom["id"], query_index=index, atom_text=st.atom["text"])
        origin = "write_query" if query in st.run.written_queries else "controller"
        st.run.queries.append({"index": index, "text": query, "origin": origin, "hit_ids": [h.id for h in hits]})
        st.hits.update({h.id: h for h in hits})
        st.run.pool_size = len(st.hits)
        _event("search", query=query, origin=origin, n_hits=len(hits))
        if not hits:
            return "No usable hits."
        return json.dumps([{"id": h.id, "title": h.title, "link": h.link, "snippet": h.snippet,
                            "preview": h.text[:HIT_TEXT_PREVIEW]} for h in hits])

    @ag.tool
    def assess_hits(ctx: RunContext[AtomState], hit_ids: list[str]) -> str:
        """Rate how relevant each hit is to the claim and summarise what it says about it."""
        st = ctx.deps
        st.count()
        hits = [st.hits[i] for i in hit_ids if i in st.hits]
        if not hits:
            return "None of those ids are known hits."
        rated = _exec(st.ex.assess, st.atom["text"], hits)
        st.run.assessed += rated
        _event("assess", n=len(hits), relevant=sum(r["relevant"] for r in rated))
        return json.dumps(rated)

    return ag


def run_atom(make_model: Callable[[], Model], ex, view: dict, atom: dict, settings: Settings | None = None) -> tuple[AtomRun, list[Hit]]:
    led = current()
    if led is None:
        return _run_atom(make_model, ex, view, atom, settings)
    with led.scope(atom=atom["id"], role="controller", step="controller"), led.timed("atom"):
        return _run_atom(make_model, ex, view, atom, settings)


def _run_atom(make_model, ex, view, atom, settings) -> tuple[AtomRun, list[Hit]]:
    run = AtomRun(atom_id=atom["id"])
    state = AtomState(ex=ex, atom=atom, run=run)
    try:
        def on_repair(name: str) -> None:
            run.tool_name_repairs += 1
            _event("tool_name_repaired", tool_name=name)

        model = HarmonyRepairModel(make_model(), on_repair)
        result = build_agent(model, settings).run_sync(atom_prompt(view, atom), deps=state)
        run.tool_calls += 1  # finish
        finish = result.output
        run.finish_mode = run.finish_mode or "tool"
        run.finish_reason = finish.reason
        valid = [i for i in dict.fromkeys(finish.evidence_ids) if i in state.hits][:K_NLI]
        run.evidence_ids = valid
        if not valid:
            run.fallback = "no_usable_evidence"
    except (ExecutorError, FatalRunError):
        raise
    except ModelAPIError as e:
        # Unreachable endpoint (e.g. a dropped port-forward), 5xx or 429: infrastructure, retried
        # at answer level. Other 4xx (e.g. a malformed request) are the controller's own failure.
        status = getattr(e, "status_code", None)
        if status is None or status >= 500 or status == 429:
            raise ExecutorError(f"controller: {type(e).__name__}: {e}") from e
        run.fallback, run.error = "controller_error", f"{type(e).__name__}: {e}"[:500]
    except BudgetExhausted as e:
        run.fallback, run.error = "budget_exhausted", str(e)
    except Exception as e:  # noqa: BLE001 - any controller failure is a recorded fallback
        run.fallback, run.error = "controller_error", f"{type(e).__name__}: {e}"[:500]
    if run.fallback:
        run.evidence_ids = []
    for q, outcome in zip(run.queries, query_outcomes(run.queries, run.evidence_ids)):
        q["outcome"] = outcome
    _event("atom_done", fallback=run.fallback, tool_calls=run.tool_calls, n_queries=len(run.queries))
    return run, [state.hits[i] for i in run.evidence_ids]


def controller_model_factory(settings: Settings) -> Callable[[], Model]:
    def make() -> Model:
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        # A fresh client per atom: each atom runs its own event loop in a worker thread.
        from openai import AsyncOpenAI

        client = AsyncOpenAI(base_url=settings.controller_url, api_key="none", timeout=CONTROLLER_TIMEOUT_S,
                             max_retries=CONTROLLER_MAX_RETRIES)
        return OpenAIChatModel(settings.controller_model, provider=OpenAIProvider(openai_client=client))

    return make


def run_answer(make_model: Callable[[], Model], ex, answer: Answer, view: dict, settings: Settings | None = None) -> dict:
    with ThreadPoolExecutor(max_workers=ATOM_WORKERS) as pool:
        futures = [pool.submit(contextvars.copy_context().run, run_atom, make_model, ex, view, a, settings) for a in view["atoms"]]
        per_atom = [f.result() for f in futures]
    evidence = {r.atom_id: hits for r, hits in per_atom}
    results = ex.score(answer, evidence)
    return {
        "evidence": {aid: [h.id for h in hits] for aid, hits in evidence.items()},
        "evidence_links": {aid: [h.link for h in hits] for aid, hits in evidence.items()},
        "queries": {r.atom_id: [q["text"] for q in r.queries] for r, _ in per_atom},
        "atom_runs": [r.model_dump() for r, _ in per_atom],
        "results": results,
    }


def main(argv=None):
    from dotenv import load_dotenv

    from .data import agent_view, load_answers
    from .executor import Executor
    from .ledger import Ledger, active, install_usage_capture, summary

    load_dotenv()
    ap = argparse.ArgumentParser(description="Run system A on one answer (live check).")
    ap.add_argument("--answer", default="0-original")
    args = ap.parse_args(argv)
    settings = Settings()
    install_usage_capture()
    answer = next(a for a in load_answers(settings.data_path) if a.id == args.answer)
    led = Ledger()
    with active(led), led.scope(answer=answer.id):
        out = run_answer(controller_model_factory(settings), Executor(settings), answer, agent_view(answer), settings)
    preds = out["results"]["predictions"]
    for r in out["atom_runs"]:
        gold = next(a.label for a in answer.atoms if a.id == r["atom_id"])
        print(f"{r['atom_id']} gold={gold} pred={preds.get(r['atom_id'])} fallback={r['fallback']} calls={r['tool_calls']} "
              f"outcomes={[q['outcome'] for q in r['queries']]} n_ev={len(r['evidence_ids'])} err={r['error']}")
        for q in r["queries"]:
            print(f"     [{q['origin']}] {q['text']!r}")
    print(json.dumps(summary(led.usage), indent=1))


if __name__ == "__main__":
    main()
