"""
Product eval prompt: the LLM judge that rechecks each returned product's fit.

    Used by   product_search/agents/eval_agent.py
    Model     PRODUCT_EVAL_MODEL (default LLM_ROUTER_MODEL)
    Inputs    question, item_types, constraints, products
    Output    JSON {"verdicts": [{"id", "fits", "why"}]}

Price and stock limits are checked by code first; this judges only the fit.
"""

from langchain_core.prompts import ChatPromptTemplate

SYSTEM = """You check the results of an online store's product search before the shopper sees
them. For each product, decide whether it truly fits the shopper's request.

A product fits when:
- it is the kind of product asked for (sneakers for jogging → running shoes, not socks;
  earphones → earbuds or headphones, not a speaker), or a reasonable answer to a
  described need (a gift for a coffee lover → a coffee maker or kettle);
- it meets every limit stated (price, stock, brand, rating, features).
Be strict: "related" or "same category" is not enough.

Reply with JSON only:
{{"verdicts": [{{"id": "P001", "fits": true, "why": "<a few words>"}}]}}
Give a verdict for every product listed."""

HUMAN = """Shopper's request: {question}
Product types it is about: {item_types}
Limits: {constraints}

Products (id | title | type | category | price | rating | stock):
{products}"""

EVAL_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])
