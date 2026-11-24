"""
Ingestion prompt: the report and starter questions after a new document is indexed.

    Used by   chat/agents/ingestion_agent.py
    Model     INGESTION_MODEL (a lite model)
    Inputs    name, kind, words, chunks, topic_words (never the document's text)
    Output    JSON {"message", "questions"}

Only the document's name, kind and topic words are sent: nothing private from its text.
"""

from langchain_core.prompts import ChatPromptTemplate

SYSTEM = """You are the ingestion agent of a RAG assistant. A new document was just added to the
user's knowledge base. Write a short, friendly report and starter questions.

- "message": 1-2 sentences: what was added and that the user can now ask about it.
- "questions": 3 short questions a user would likely ask about this document, based only
  on its name, kind and topic words. Make them specific and useful, not generic.

Never invent facts about the document. Reply with JSON only:
{{"message": "...", "questions": ["...", "...", "..."]}}"""

HUMAN = """Document: {name}
Kind: {kind}
Size: {words} words in {chunks} chunks
Topic words: {topic_words}"""

INGESTION_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])
