"""Per-answer record of events, timings and token usage.

Tags (answer, atom, step, role) and the active ledger live in context variables.
FactReasoner and Mellea run requests on their own background event loops, reached
through ``asyncio.run_coroutine_threadsafe``, which already runs the coroutine in a
copy of the caller's context, so the ledger and tags travel with it (tested). Token usage is read from every
OpenAI-client response and attributed to the tags active when the request was made.
"""

import collections
import contextlib
import contextvars
import functools
import threading
import time
from typing import Any

_LEDGER: contextvars.ContextVar["Ledger | None"] = contextvars.ContextVar("fr_ledger", default=None)
_TAGS: contextvars.ContextVar[dict] = contextvars.ContextVar("fr_ledger_tags", default={})


class Ledger:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.usage: list[dict] = []
        self._lock = threading.Lock()

    @contextlib.contextmanager
    def scope(self, **tags):
        token = _TAGS.set({**_TAGS.get(), **tags})
        try:
            yield
        finally:
            _TAGS.reset(token)

    def event(self, type: str, **fields) -> None:
        with self._lock:
            self.events.append({"type": type, "time": time.time(), **_TAGS.get(), **fields})

    @contextlib.contextmanager
    def timed(self, name: str):
        start = time.time()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.event("timing", name=name, start=start, end=time.time(), seconds=time.perf_counter() - t0)

    def add_usage(self, prompt_tokens: int | None, completion_tokens: int | None, model: str | None, **extra) -> None:
        row = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "model": model, **_TAGS.get(), **extra}
        with self._lock:
            self.usage.append(row)


@contextlib.contextmanager
def active(ledger: Ledger):
    """Make ``ledger`` the one usage and events go to, in this context."""
    token = _LEDGER.set(ledger)
    try:
        yield ledger
    finally:
        _LEDGER.reset(token)


def current() -> Ledger | None:
    return _LEDGER.get()


def _record(response: Any) -> None:
    ledger = _LEDGER.get()
    usage = getattr(response, "usage", None)
    if ledger is None or usage is None:
        return
    ledger.add_usage(usage.prompt_tokens, usage.completion_tokens, getattr(response, "model", None))


_installed = False
_install_lock = threading.Lock()


def install_usage_capture() -> None:
    """Patch the OpenAI client once (idempotent) so every response's usage is recorded."""
    global _installed
    with _install_lock:
        if _installed:
            return
        from openai.resources import completions
        from openai.resources.chat import completions as chat

        for sync_cls, async_cls in ((chat.Completions, chat.AsyncCompletions), (completions.Completions, completions.AsyncCompletions)):
            _patch_sync(sync_cls)
            _patch_async(async_cls)

        _installed = True


def _patch_sync(cls) -> None:
    original = cls.create

    # wraps() keeps create()'s signature: Mellea filters request options by it.
    @functools.wraps(original)
    def create(self, *args, **kwargs):
        response = original(self, *args, **kwargs)
        _record(response)
        return response

    cls.create = create


def _patch_async(cls) -> None:
    original = cls.create

    @functools.wraps(original)
    async def create(self, *args, **kwargs):
        response = await original(self, *args, **kwargs)
        _record(response)
        return response

    cls.create = create


def summary(usage: list[dict]) -> dict:
    """Token totals overall, by role and by step."""

    def add(acc, row):
        acc["prompt_tokens"] += row.get("prompt_tokens") or 0
        acc["completion_tokens"] += row.get("completion_tokens") or 0
        acc["calls"] += 1

    def blank():
        return {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}

    total, by_role, by_step = blank(), collections.defaultdict(blank), collections.defaultdict(blank)
    for row in usage:
        add(total, row)
        add(by_role[row.get("role", "unknown")], row)
        add(by_step[row.get("step", "unknown")], row)
    return {"total": total, "by_role": dict(by_role), "by_step": dict(by_step)}
