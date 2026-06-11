from enum import Enum

from pydantic import BaseModel, Field
from pydantic_ai import Agent


class SearchMode(str, Enum):
    GOOGLE = "google"
    SEMANTIC = "semantic"
    KEYWORD = "keyword"


class SearchQuery(BaseModel):
    query: str = Field(description="A single search query string")


class QueryBuilderResult(BaseModel):
    mode: SearchMode = Field(description="The search mode used")
    claim: str = Field(description="The original atomic claim")
    queries: list[SearchQuery] = Field(description="Generated search queries for this claim")


PROMPT_GOOGLE = """
You are a search query generator. Given an atomic factual claim, produce 2–4 diverse
Google-style search queries that would help retrieve web pages or articles to verify it.

Guidelines:
- Vary phrasing: use natural language questions, declarative phrases, and shorter lookups.
- Include the key named entities and specifics from the claim.
- Queries should be what a human would actually type into Google.
- Do not invent facts not present in the claim.

Example:
CLAIM: The Perseverance rover landed in Jezero Crater in February 2021.
QUERIES:
  - "Perseverance rover Jezero Crater landing date"
  - "When did Perseverance land on Mars?"
  - "NASA Perseverance February 2021 landing"
  - "Jezero Crater Perseverance mission"
"""

PROMPT_SEMANTIC = """
You are a search query generator for the NASA Science Discovery Engine (SDE), a search
index over NASA datasets, publications, mission pages, and planetary science resources.

Given an atomic factual claim, produce 2–4 descriptive phrases optimised for semantic /
vector similarity search against this NASA-specific corpus.

Guidelines:
- Write full, context-rich phrases — not questions, not keyword lists.
- Always ground queries in the NASA/space-science domain. Prefer terms like "NASA",
  "Mars mission", "planetary science", "spacecraft", "rover", "astrobiology" where
  relevant — this narrows retrieval to the right corpus.
- Each phrase should capture the meaning of the claim from a slightly different angle
  to improve recall across embedding spaces.
- Do not invent facts not present in the claim.

Example:
CLAIM: The Perseverance rover landed in Jezero Crater in February 2021.
QUERIES:
  - "NASA Perseverance Mars rover landing at Jezero Crater 2021"
  - "Mars 2020 mission touchdown in ancient lake bed Jezero Crater"
  - "Perseverance rover arrival on Mars surface February 2021"
  - "robotic exploration of Jezero Crater by Perseverance spacecraft"
"""

PROMPT_KEYWORD = """
You are a search query generator. Given an atomic factual claim, produce 2–4 concise
keyword queries suited for BM25 / inverted-index (keyword) search engines.

Guidelines:
- Strip stopwords and filler; keep only content-bearing terms.
- Vary by selecting different subsets of the key terms in the claim.
- Short and precise — typically 2–5 words per query.
- Do not invent facts not present in the claim.

Example:
CLAIM: The Perseverance rover landed in Jezero Crater in February 2021.
QUERIES:
  - "Perseverance Jezero Crater landing"
  - "Mars rover 2021 touchdown"
  - "Perseverance February 2021"
  - "Jezero Crater NASA rover"
"""

_agents: dict[SearchMode, Agent] = {}

_PROMPTS = {
    SearchMode.GOOGLE: PROMPT_GOOGLE,
    SearchMode.SEMANTIC: PROMPT_SEMANTIC,
    SearchMode.KEYWORD: PROMPT_KEYWORD,
}


def _get_agent(mode: SearchMode) -> Agent:
    if mode not in _agents:
        _agents[mode] = Agent(
            "openai-chat:gpt-4.1-mini",
            output_type=QueryBuilderResult,
            system_prompt=_PROMPTS[mode],
        )
    return _agents[mode]


async def build_queries(claim: str, mode: SearchMode = SearchMode.GOOGLE) -> QueryBuilderResult:
    result = await _get_agent(mode).run(f"CLAIM: {claim}")
    result.output.mode = mode
    result.output.claim = claim
    return result.output
