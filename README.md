# Agentic FactReasoner

Compares two ways of running [FactReasoner](https://github.com/IBM/FactReasoner) on the
human-written answers of a long-form factuality dataset (`<path/to/data>`), with its gold atoms held fixed:

- **P, pipeline:** FactReasoner's query builder, Serper top 3, NLI and Merlin.
- **A, agent:** a gpt-oss-20b controller runs a loop per atom (write a query, search, assess
  hits, finish with at most 3 passages); granite-4.2-8b does the FactReasoner calls; the chosen
  passages go through the same NLI and Merlin step.

Design: `docs/superpowers/specs/2026-11-24-pipeline-vs-agent-design.md`.
Earlier prototypes are kept in `old/` (not packaged).

## Setup

```bash
uv sync
# .env: SERPER_API_KEY=...
kubectl -n author-reasoner port-forward svc/granite-4-2-8b-logprobs 8010:80 &   # executor
kubectl -n author-reasoner port-forward svc/gpt-oss-20b-tools 8020:80 &         # controller
export MERLIN_PATH=/path/to/merlin
```

Settings (env overrides): `EXECUTOR_URL`, `CONTROLLER_URL`, `MERLIN_PATH`, `FR_CACHE_DIR`,
`DATA_PATH`. See `agentic_factreasoner/config.py`.

## Run

```bash
# one system, one repeat, all 100 answers (resumes; --limit-pairs N for a smoke run)
uv run python -m agentic_factreasoner.run --system P --repeat 1 --out-dir runs/exp
uv run python -m agentic_factreasoner.run --system A --repeat 1 --out-dir runs/exp
# quality, behaviour and cost tables (mean ± sd over repeats) -> runs/exp/report.{md,json}
uv run python -m agentic_factreasoner.report --out-dir runs/exp
# one answer, printed (live checks)
uv run python -m agentic_factreasoner.pipeline --answer 0-original
uv run python -m agentic_factreasoner.agent --answer 0-original
```

Each run writes one JSONL row per answer: evidence, FactReasoner results, the agent's per-atom
record (queries with accepted/rewritten/discarded outcomes, assessed hits, fallback reason),
token usage per call (role and step), timings and FactReasoner fallbacks.

Notes:
- Needs FactReasoner branch `fix/in-memory-vectorstore-per-page` (whole pages are chunked and
  the chunks closest to the atom form the passage).
- kubectl port-forwards drop under load; run them in a restart loop
  (`while true; do kubectl port-forward ...; sleep 2; done`).
- The controller is `deploy/gpt-oss-20b-tools.json` (vLLM with `--enable-auto-tool-choice
  --tool-call-parser openai`).

## Tests

```bash
uv run pytest
```
