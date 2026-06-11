from typing import Literal

import httpx
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext

SDE_BASE_URL = "https://d2kqty7z3q8ugg.cloudfront.net"


class SDESearchParams(BaseModel):
    search_term: str = Field(description="Natural language search query for NASA science data")
    page: int = Field(default=1, ge=1, description="Page number for pagination")
    page_size: int = Field(default=5, ge=1, le=100, description="Number of results to return")
    search_type: Literal["hybrid", "vector", "keyword"] = Field(
        default="hybrid",
        description="Search mode: hybrid (vector+keyword), vector (semantic), or keyword (text-based)",
    )


class SDEDocument(BaseModel):
    title: str = Field(description="Document or dataset title")
    url: str = Field(description="Direct link to the resource")
    content: str = Field(description="Abstract or relevant text snippet")
    score: float = Field(description="Relevance score from the search engine")


class SDESearchResult(BaseModel):
    total_count: int = Field(description="Total number of matching documents in the index")
    documents: list[SDEDocument] = Field(description="Returned documents for this page")


agent = Agent(
    "openai-chat:gpt-4.1-mini",
    system_prompt=(
        "You are a NASA science data assistant. "
        "Use the search_sde tool to find relevant NASA datasets, publications, and resources. "
        "Summarize results clearly, including titles, links, and key details."
    ),
)


@agent.tool
async def search_sde(ctx: RunContext, params: SDESearchParams) -> SDESearchResult:
    """Query the NASA Science Discovery Engine (SDE) vector search API."""
    payload = {
        "search_term": params.search_term,
        "page": params.page,
        "pageSize": params.page_size,
        "search_type": params.search_type,
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(f"{SDE_BASE_URL}/api/search", json=payload)
        response.raise_for_status()
        data = response.json()

    documents = [
        SDEDocument(
            title=doc.get("title") or doc.get("name") or "Untitled",
            url=doc.get("url") or doc.get("readme_url") or "",
            content=doc.get("full_text") or doc.get("description") or doc.get("relevant_content") or "",
            score=doc.get("score") or doc.get("_score") or 0.0,
        )
        for doc in data.get("documents", [])
    ]
    return SDESearchResult(total_count=data.get("total_count", 0), documents=documents)
