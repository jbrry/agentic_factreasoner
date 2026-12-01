"""Run one system over the dataset answers for one repeat, one JSONL row per answer.

    uv run python -m agentic_factreasoner.run --system P --repeat 1 --out-dir runs/exp
    uv run python -m agentic_factreasoner.run --system A --repeat 1 --out-dir runs/exp --limit-pairs 2

Rows already written with valid=true are skipped, so a stopped run resumes. An answer
that raises, or during which FactReasoner records an infrastructure fallback
(generation_error, retrieval_error, timeout), is retried; after --max-attempts it is
written with valid=false and the report leaves it out of both systems.
"""

import argparse
import collections
import contextvars
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from .config import Settings
from .data import Answer
from .executor import FatalRunError
from .ledger import Ledger, active, current, summary

INFRA_FAILURES = {"generation_error", "retrieval_error", "timeout"}

_hooked = False


def install_fr_fallback_hook() -> None:
    """Also record every FactReasoner fallback as an event in the active ledger."""
    global _hooked
    if _hooked:
        return
    import fact_reasoner.telemetry as frt

    original = frt.count_fallback

    def count_fallback(component, reason):
        led = current()
        if led is not None:
            led.event("fr_fallback", component=component, reason=reason)
        original(component, reason)

    frt.count_fallback = count_fallback
    _hooked = True


def _fallbacks(led: Ledger) -> dict:
    c = collections.Counter(f"{e['component']}:{e['reason']}" for e in led.events if e["type"] == "fr_fallback")
    return dict(c)


def _one(system: str, repeat: int, answer: Answer, answer_fn: Callable[[Answer], dict], max_attempts: int, sleep) -> dict:
    for attempt in range(1, max_attempts + 1):
        led = Ledger()
        start = time.perf_counter()
        out, error = {}, None
        with active(led), led.scope(answer=answer.id):
            try:
                out = answer_fn(answer)
            except FatalRunError:
                raise
            except Exception as e:  # noqa: BLE001
                error = f"{type(e).__name__}: {e}"[:2000]
        fallbacks = _fallbacks(led)
        infra = {k: v for k, v in fallbacks.items() if k.split(":", 1)[1] in INFRA_FAILURES}
        valid = error is None and not infra
        if valid or attempt == max_attempts:
            break
        sleep(5 * attempt)
    timings = [e for e in led.events if e["type"] == "timing"]
    return {
        "system": system, "repeat": repeat, "id": answer.id, "pair": answer.pair, "side": answer.side,
        "corruption_type": answer.corruption_type, "valid": valid, "attempts": attempt,
        "error": error or (f"infrastructure fallbacks: {infra}" if infra else None),
        "wall_seconds": time.perf_counter() - start, "fallbacks": fallbacks,
        "usage_summary": summary(led.usage), "timings": timings,
        "events": [e for e in led.events if e["type"] != "timing"], "usage": led.usage, **out,
    }


def run_rows(system: str, repeat: int, answers: list[Answer], answer_fn: Callable[[Answer], dict], out_path: str,
             concurrency: int = 4, max_attempts: int = 3, sleep=time.sleep) -> None:
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            done = {r["id"] for r in map(json.loads, filter(str.strip, f)) if r.get("valid")}
    todo = [a for a in answers if a.id not in done]
    print(f"{system} r{repeat}: {len(answers)} answers, {len(done)} done, {len(todo)} to run -> {out_path}", flush=True)
    lock = threading.Lock()
    with open(out_path, "a") as f, ThreadPoolExecutor(max_workers=concurrency) as pool:
        def work(a):
            row = _one(system, repeat, a, answer_fn, max_attempts, sleep)
            with lock:
                f.write(json.dumps(row, default=str) + "\n")
                f.flush()
            print(f"  {a.id} valid={row['valid']} attempts={row['attempts']} {row['wall_seconds']:.0f}s"
                  f"{'  ' + row['error'][:120] if row['error'] else ''}", flush=True)

        futures = [pool.submit(contextvars.copy_context().run, work, a) for a in todo]
        try:
            for fut in futures:
                fut.result()
        except FatalRunError:
            # Nothing queued can succeed: stop now rather than run (and fail) the rest.
            pool.shutdown(wait=True, cancel_futures=True)
            raise


def _git(path: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def write_meta(path: str, settings: Settings, extra: dict) -> None:
    import fact_reasoner

    fr_root = os.path.dirname(os.path.dirname(os.path.dirname(fact_reasoner.__file__)))
    meta = {"settings": settings.public(), "git": {"agentic_factreasoner": _git(os.path.dirname(__file__)),
                                                   "fact_reasoner": _git(fr_root)}, **extra}
    with open(path, "w") as f:
        json.dump(meta, f, indent=1, default=str)


def main(argv=None):
    from dotenv import load_dotenv

    from . import agent, pipeline
    from .data import agent_view, load_answers
    from .executor import Executor
    from .ledger import install_usage_capture

    load_dotenv(os.path.join(os.getcwd(), ".env"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=["P", "A"], required=True)
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-attempts", type=int, default=3)
    args = ap.parse_args(argv)

    settings = Settings()
    install_usage_capture()
    install_fr_fallback_hook()
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, f"{args.system}-r{args.repeat}")
    answers = load_answers(settings.data_path, limit_pairs=args.limit_pairs)
    ex = Executor(settings)
    if args.system == "P":
        answer_fn = lambda a: pipeline.run_answer(ex, a)  # noqa: E731
    else:
        make_model = agent.controller_model_factory(settings)
        answer_fn = lambda a: agent.run_answer(make_model, ex, a, agent_view(a), settings)  # noqa: E731
    started = time.time()
    write_meta(stem + ".meta.json", settings, {"system": args.system, "repeat": args.repeat, "started": started,
                                               "limit_pairs": args.limit_pairs, "concurrency": args.concurrency})
    run_rows(args.system, args.repeat, answers, answer_fn, stem + ".jsonl", args.concurrency, args.max_attempts)
    write_meta(stem + ".meta.json", settings, {"system": args.system, "repeat": args.repeat, "started": started,
                                               "finished": time.time(), "limit_pairs": args.limit_pairs,
                                               "concurrency": args.concurrency})


if __name__ == "__main__":
    main()
