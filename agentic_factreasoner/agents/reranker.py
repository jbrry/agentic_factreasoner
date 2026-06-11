from pydantic import BaseModel, Field
from pydantic_ai import Agent

from agentic_factreasoner.tools.sde_search import SearchContext

RERANKER_SYSTEM_PROMPT = """
You are a relevance judge for a fact-checking system. You will be given an atomic factual
claim and a numbered list of retrieved document contexts.

Your job is to score each context by how useful it is for verifying or refuting the claim.

Scoring criteria:
- 1.0  — Directly addresses the claim with specific, matching facts (names, dates, numbers).
- 0.7  — Strongly related topic and provides useful supporting or contradicting evidence.
- 0.4  — Partially related; touches the same domain but does not directly address the claim.
- 0.1  — Loosely related or only shares keywords; unlikely to help verify the claim.
- 0.0  — Unrelated or generic filler content.

Return every context with its index and score. Order does not matter — the caller will sort.
"""


class ContextScore(BaseModel):
    index: int = Field(description="0-based index of the context in the input list")
    relevance: float = Field(description="Relevance score between 0.0 and 1.0", ge=0.0, le=1.0)


class RerankResult(BaseModel):
    scores: list[ContextScore] = Field(description="Relevance score for each context, in any order")


_reranker_agent: Agent | None = None

_CONTENT_SNIPPET = 300


def _get_reranker_agent() -> Agent:
    global _reranker_agent
    if _reranker_agent is None:
        _reranker_agent = Agent(
            "openai-chat:gpt-4.1-mini",
            output_type=RerankResult,
            system_prompt=RERANKER_SYSTEM_PROMPT,
        )
    return _reranker_agent


def _build_prompt(claim: str, contexts: list[SearchContext]) -> str:
    lines = [f"CLAIM: {claim}\n\nCONTEXTS:"]
    for i, ctx in enumerate(contexts):
        snippet = ctx.content[:_CONTENT_SNIPPET].replace("\n", " ")
        lines.append(f"[{i}] title: {ctx.title}\n    snippet: {snippet}")
    return "\n".join(lines)


async def rerank(
    claim: str,
    contexts: list[SearchContext],
    top_k: int = 3,
) -> list[SearchContext]:
    if len(contexts) <= top_k:
        return contexts

    prompt = _build_prompt(claim, contexts)
    result = await _get_reranker_agent().run(prompt)

    scored = sorted(result.output.scores, key=lambda s: s.relevance, reverse=True)
    top_indices = [s.index for s in scored[:top_k] if s.index < len(contexts)]
    return [contexts[i] for i in top_indices]
