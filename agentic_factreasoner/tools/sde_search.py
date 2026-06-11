import asyncio

import httpx
from pydantic import BaseModel, Field

from agentic_factreasoner.agents.query_builder import SearchMode, build_queries

SDE_BASE_URL = "https://d2kqty7z3q8ugg.cloudfront.net"


class SearchContext(BaseModel):
    source_query: str = Field(description="The search query that retrieved this context")
    title: str = Field(description="Document or dataset title")
    url: str = Field(description="Direct link to the resource")
    content: str = Field(description="Abstract or relevant text snippet")
    score: float = Field(description="Relevance score from SDE")


async def _sde_search(query: str, page_size: int = 5, search_type: str = "hybrid") -> list[SearchContext]:
    payload = {
        "search_term": query,
        "page": 1,
        "pageSize": page_size,
        "search_type": search_type,
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(f"{SDE_BASE_URL}/api/search", json=payload)
        response.raise_for_status()
        data = response.json()

    return [
        SearchContext(
            source_query=query,
            title=doc.get("title") or doc.get("name") or "Untitled",
            url=doc.get("url") or "",
            content=doc.get("full_text") or doc.get("description") or doc.get("relevant_content") or "",
            score=doc.get("_score") or doc.get("score") or 0.0,
        )
        for doc in data.get("documents", [])
    ]


async def _process_claim(claim_id: str, claim_text: str, results_per_query: int) -> tuple[str, list[SearchContext]]:
    query_result = await build_queries(claim_text, mode=SearchMode.SEMANTIC)

    search_tasks = [_sde_search(q.query, results_per_query) for q in query_result.queries]
    batches = await asyncio.gather(*search_tasks, return_exceptions=True)

    seen_urls: set[str] = set()
    contexts: list[SearchContext] = []
    for batch in batches:
        if isinstance(batch, Exception):
            print(f"  [ERROR] SDE search failed for claim {claim_id}: {batch}")
            continue
        for ctx in batch:
            if ctx.url and ctx.url not in seen_urls:
                seen_urls.add(ctx.url)
                contexts.append(ctx)
            elif not ctx.url:
                print(f"  [WARN] Dropping doc with empty URL for claim {claim_id}: {ctx.title!r}")

    return claim_id, contexts
