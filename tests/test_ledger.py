import httpx
import openai

from agentic_factreasoner.ledger import Ledger, active, install_usage_capture, summary

COMPLETION = {
    "id": "x", "object": "chat.completion", "created": 0, "model": "granite-4.2-8b",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
}


def _fake_async_client():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=COMPLETION))
    return openai.AsyncOpenAI(api_key="x", base_url="http://fake/v1", http_client=httpx.AsyncClient(transport=transport))


async def _call(client):
    return await client.chat.completions.create(model="granite-4.2-8b", messages=[{"role": "user", "content": "hi"}])


def test_scope_nesting():
    led = Ledger()
    with active(led), led.scope(answer="0-original"), led.scope(atom="a1", step="query"):
        led.event("x", n=1)
    ev = led.events[0]
    assert (ev["type"], ev["answer"], ev["atom"], ev["step"], ev["n"]) == ("x", "0-original", "a1", "query", 1)


def test_timed_records_seconds():
    led = Ledger()
    with active(led), led.scope(step="nli"), led.timed("nli"):
        pass
    t = led.events[0]
    assert t["type"] == "timing" and t["name"] == "nli" and t["step"] == "nli" and t["seconds"] >= 0


async def test_usage_capture_async():
    install_usage_capture()
    led = Ledger()
    with active(led), led.scope(step="nli", role="executor"):
        await _call(_fake_async_client())
    assert led.usage == [{"prompt_tokens": 11, "completion_tokens": 7, "model": "granite-4.2-8b", "step": "nli", "role": "executor"}]


def test_usage_capture_through_fr_background_loop():
    from fact_reasoner.core._async_runner import run_coroutine

    install_usage_capture()
    led = Ledger()
    with active(led), led.scope(step="query", role="executor"):
        run_coroutine(_call(_fake_async_client()))
    assert len(led.usage) == 1 and led.usage[0]["step"] == "query"


def test_usage_capture_through_mellea_background_loop():
    from mellea.helpers.event_loop_helper import _run_async_in_thread

    install_usage_capture()
    led = Ledger()
    with active(led), led.scope(step="assess", role="executor"):
        _run_async_in_thread(_call(_fake_async_client()))
    assert len(led.usage) == 1 and led.usage[0]["step"] == "assess"


def test_no_active_ledger_records_nothing():
    import asyncio

    install_usage_capture()
    asyncio.run(_call(_fake_async_client()))  # must not raise


def test_summary_totals():
    usage = [
        {"prompt_tokens": 10, "completion_tokens": 2, "role": "executor", "step": "nli"},
        {"prompt_tokens": 5, "completion_tokens": 1, "role": "executor", "step": "query"},
        {"prompt_tokens": 100, "completion_tokens": 50, "role": "controller", "step": "controller"},
    ]
    s = summary(usage)
    assert s["by_role"]["executor"] == {"prompt_tokens": 15, "completion_tokens": 3, "calls": 2}
    assert s["by_step"]["controller"] == {"prompt_tokens": 100, "completion_tokens": 50, "calls": 1}
    assert s["total"] == {"prompt_tokens": 115, "completion_tokens": 53, "calls": 3}


def test_patched_create_keeps_the_openai_signature():
    """Mellea filters request options by create()'s signature; a bare (*args, **kwargs) drops them all."""
    import inspect

    from openai.resources import completions
    from openai.resources.chat import completions as chat

    install_usage_capture()
    for fn in (chat.Completions.create, chat.AsyncCompletions.create, completions.Completions.create, completions.AsyncCompletions.create):
        params = inspect.signature(fn).parameters
        assert "logprobs" in params and "extra_body" in params and "max_tokens" in params
