"""
Product search endpoints, over the products in MongoDB:

    GET /products/categories   categories and their product counts
    POST /products/agents      the agent workflow (product_search/agents/): the orchestrator
                               understands and plans, the search agents run in parallel or in
                               sequence, the consensus agent merges, the eval agent rechecks and
                               the fallback agent answers when nothing fits. mode = compare (all
                               agents), auto (the orchestrator picks one) or one technique.
"""

from fastapi import APIRouter, HTTPException

from product_search import store
from product_search.agents import orchestrator_agent
from product_search.api.schemas import ProductAgentsRequest
from utils.api_errors import call_or_http_error

router = APIRouter(prefix="/products", tags=["Product search"])


@router.get("/categories")
def product_categories():
    categories = call_or_http_error(store.list_categories)
    return {"categories": categories, "total": sum(c["count"] for c in categories)}


@router.post("/agents")
def product_agents(request: ProductAgentsRequest):
    """
    Returns the plan, every agent's results with its start/end time, the consensus after
    the eval agent's check, the evaluation (precision per agent), the fallback reply if any,
    and the wall time against the agents' total time.
    """
    if not request.query.strip():
        raise HTTPException(400, "Query must not be empty.")
    if request.execution not in ("parallel", "sequential"):
        raise HTTPException(400, "execution must be parallel or sequential.")
    return call_or_http_error(orchestrator_agent.run, {**request.model_dump(), "query": request.query.strip()})
