# Agentic FactReasoner

An agentic fact-checking pipeline for NASA science content. LLM agents handle atomization, evidence retrieval, and reranking; the [FactReasoner](docs/code/FactReasoner) library handles NLI classification and probabilistic scoring via a Markov network and Merlin.

## Pipeline

```
Response text
    │
    ▼
[1] Atomizer agent          — extracts verifiable atomic claims (pydantic-ai + GPT-4.1-mini)
    │
    ▼
[2] Query builder agent     — generates semantic SDE search queries per claim
    │
    ▼
[3] SDE search              — retrieves evidence contexts from NASA Science Discovery Engine
    │
    ▼
[4] Reranker agent          — scores and selects top-k contexts per claim
    │
    ▼
[5] FactReasoner            — NLI + Markov network + Merlin probabilistic scoring
    │
    ▼
JSON output with per-atom support labels and factuality scores
```

## Setup

```bash
uv sync
cp .env.example .env   # add your OPENAI_API_KEY
```

`.env`:
```
OPENAI_API_KEY=sk-...
```

Merlin binary is required for the final scoring step. Set `MERLIN_PATH` in `run_pipeline.py` to point to your build.

## Usage

```bash
uv run run_pipeline.py
```

Output is written to `pipeline_output.json`.

To use individual agents in your own code:

```python
from agentic_factreasoner import atomize, AtomizationMode, build_queries, SearchMode, rerank

# Atomize a response into verifiable claims
result = await atomize(response_text, mode=AtomizationMode.VERIFIABLE)

# Build SDE search queries for a claim
queries = await build_queries(claim_text, mode=SearchMode.SEMANTIC)

# Rerank retrieved contexts
top_contexts = await rerank(claim_text, contexts, top_k=3)
```

## Package structure

```
agentic_factreasoner/
├── agents/
│   ├── atomizer.py       — FULL and VERIFIABLE atomization modes
│   ├── query_builder.py  — Google, Semantic, and Keyword query modes
│   ├── reranker.py       — relevance scoring and top-k selection
│   └── sde.py            — standalone SDE search agent with tool use
├── tools/
│   └── sde_search.py     — direct SDE HTTP search, deduplication, claim→contexts mapping
└── utils/
    └── fr_bridge.py      — converts pipeline output to FactReasoner Atom/Context objects
```

## Atomization modes

| Mode | Description |
|---|---|
| `FULL` | Extracts every atomic unit from the text, including general statements |
| `VERIFIABLE` | Extracts only specific, checkable claims with named entities, dates, or measurements |

## Query builder modes

| Mode | Description |
|---|---|
| `SEMANTIC` | Rich descriptive phrases for SDE vector similarity search |
| `GOOGLE` | Natural language queries suited for web search |
| `KEYWORD` | Short BM25-style keyword queries |

## Dependencies

- [pydantic-ai](https://pydantic.dev/docs/ai/overview/) — agent framework
- [OpenAI GPT-4.1-mini](https://platform.openai.com/docs/models) — LLM for all agents
- [NASA SDE](https://sciencediscoveryengine.nasa.gov) — vector search over NASA datasets and publications
- [FactReasoner](docs/code/FactReasoner) — NLI extraction, Markov network, and Merlin scoring (local editable install)