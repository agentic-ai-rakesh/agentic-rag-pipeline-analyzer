"""
Query rewrite prompt ("Understand query with LLM"): turns a question into better search words.

    Used by   chat/llm_answer.py rewrite_query()
    Model     QUERY_REWRITE_MODEL (a lite model)
    Inputs    question (already PII-masked), hint (question words the documents don't contain)
    Output    JSON {"query", "changes"}
"""

from langchain_core.prompts import ChatPromptTemplate

SYSTEM = """You turn a user's question into a better search query for a document search
engine (keyword + meaning search over the user's own documents).

- Expand abbreviations, short forms and slang into full words, and keep the
  original term too (e.g. "gcp" -> "GCP Google Cloud Platform", "exp" -> "experience").
- Fix spelling mistakes. Translate to English if needed.
- Add one or two common synonyms only when they help (e.g. "salary" -> "salary compensation").
- Keep the meaning exactly: do not answer the question, add facts, or change what is asked.
- Keep placeholders such as <PERSON> as they are.

Reply with JSON only: {{"query": "<rewritten search query>", "changes": "<what you changed, short>"}}"""

HUMAN = """Question: {question}{hint}"""

QUERY_REWRITE_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])
