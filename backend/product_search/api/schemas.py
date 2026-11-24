"""Request models of the product search API."""

from typing import Optional

from pydantic import BaseModel, Field

from product_search.store import MIN_SCORE


class ProductAgentsRequest(BaseModel):
    query: str
    category: Optional[str] = None
    min_price: Optional[float] = Field(None, ge=0)
    max_price: Optional[float] = Field(None, ge=0)
    top_k: int = Field(5, gt=0, le=20)
    min_score: float = Field(MIN_SCORE, ge=0, le=1, description="Keyword agent: minimum word-match score")
    mode: str = Field("compare", description="compare (all agents), auto (the orchestrator picks one), "
                                             "or one of keyword, bm25, semantic, hybrid, llm")
    execution: str = Field("parallel", description="parallel or sequential (for more than one agent)")
    allow_llm: bool = Field(True, description="Let the LLM search agent, the LLM orchestrator and the "
                                              "LLM eval judge run")
    model: Optional[str] = Field(None, description='LLM search agent: "auto" (model routing) or a model id')
