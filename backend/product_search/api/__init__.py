"""
Product search API (mounted by backend/main.py):

    routes.py   GET /products/categories, POST /products/agents
    schemas.py  request models
"""

from product_search.api.routes import router

__all__ = ["router"]
