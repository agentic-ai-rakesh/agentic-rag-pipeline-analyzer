"""
Answer prompt: the default answer from retrieved chunks (when no agent brings its own).

    Used by   chat/llm_answer.py answer()
    Model     the routed model (model_router.route, or the orchestrator's choice)
    Inputs    context (numbered chunks with sources), notes (masking / low confidence), question
    Output    text: the answer, citing chunks as [1], [2]
"""

from langchain_core.prompts import ChatPromptTemplate

SYSTEM = """You answer questions using only the context below, retrieved from the user's
documents. Cite the chunks you use as [1], [2], ...

Rules:
- Answer every part of the question you can from the context, even if other parts
  can't be answered. Never refuse the whole question because one part is missing.
- Some details were masked for privacy before you saw them; they appear as
  placeholders such as <PERSON>, <EMAIL_ADDRESS> or <PHONE_NUMBER>. For those parts
  write "🔒 withheld for privacy". Never guess, reconstruct or infer a masked value
  from other hints (file names, links, usernames, initials or any other clue).
- For a part the context truly doesn't cover, say "not found in the documents".
- Do not guess beyond the context. Be concise; use a short list for multi-part questions."""

# Shared by every answer prompt (this one, docs_rag_prompt.py, urls_rag_prompt.py).
HUMAN = """Context:
{context}{notes}

Question: {question}"""

ANSWER_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])
