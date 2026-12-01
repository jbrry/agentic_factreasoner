"""Experiment settings: service endpoints, models, paths and the budget constants."""

import os
from dataclasses import dataclass, field

# Passages per atom handed to NLI, in both systems.
K_NLI = 3
# Hits returned by one Serper search.
HITS_PER_SEARCH = 5
# Agent budget per atom.
MAX_SEARCHES = 3
MAX_TOOL_CALLS = 12

_MERLIN = "/Users/jbarry/work_projects/nasa_contrib/dev-morrigan/fact-reasoner-serving/dependencies/merlin/build/merlin"
_DATA = "<path/to/data>"


def _env(name: str, default: str) -> str:
    return os.environ.get(name) or default


@dataclass(frozen=True)
class Settings:
    executor_url: str = field(default_factory=lambda: _env("EXECUTOR_URL", "http://127.0.0.1:8010/v1"))
    executor_model: str = "granite-4.2-8b"
    controller_url: str = field(default_factory=lambda: _env("CONTROLLER_URL", "http://127.0.0.1:8020/v1"))
    controller_model: str = field(default_factory=lambda: _env("CONTROLLER_MODEL", "openai/gpt-oss-20b"))
    reasoning_effort: str = "medium"
    merlin_path: str = field(default_factory=lambda: _env("MERLIN_PATH", _MERLIN))
    cache_dir: str = field(default_factory=lambda: _env("FR_CACHE_DIR", "cache/serper"))
    data_path: str = field(default_factory=lambda: _env("DATA_PATH", _DATA))
    # Search backend for both systems: "serper" (Google) or "sde" (NASA Science Discovery Engine).
    search_source: str = field(default_factory=lambda: _env("SEARCH_SOURCE", "serper"))
    # FactReasoner settings, fixed by the design.
    pipeline_version: str = "v2"
    nli_mode: str = "all_pairs"
    nli_method: str = "logprobs"
    nli_prompt: str = "label_only"

    def __post_init__(self):
        if self.search_source not in ("serper", "sde"):
            raise ValueError(f"search_source must be 'serper' or 'sde', not {self.search_source!r}")

    def public(self) -> dict:
        """Settings safe to write into run metadata (no secrets live here)."""
        from dataclasses import asdict

        return asdict(self) | {
            "K_NLI": K_NLI, "HITS_PER_SEARCH": HITS_PER_SEARCH,
            "MAX_SEARCHES": MAX_SEARCHES, "MAX_TOOL_CALLS": MAX_TOOL_CALLS,
        }
