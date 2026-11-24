"""
Fallback prompt: a polite reply when no answer is possible, with rewritten questions and options.

    Used by   chat/agents/fallback_agent.py
    Model     FALLBACK_MODEL (a lite model)
    Inputs    question, problem, details, missing_words, topic_words, pipeline_kind, available_options
    Output    JSON {"message", "reason", "suggestions", "options"}

PROBLEMS below: plain-language names for what went wrong (also used by the rules).
"""

from langchain_core.prompts import ChatPromptTemplate

SYSTEM = """You are the fallback agent of a RAG assistant that answers questions from the user's
documents. Another agent could not answer the user's question. Your job is to help the user
succeed on the next try.

Write, in a warm and polite tone (never blame the user, no technical jargon):
- "message": 2-3 sentences. Apologise briefly, say plainly why there is no answer this time,
  and what to do next.
- "reason": one short sentence naming the cause in simple words.
- "suggestions": 2-3 rewritten versions of the SAME question, more likely to match the
  documents. Method: expand abbreviations and slang to their full terms (keep the short form
  too), fix typos, use plainer or more common wording, or split a multi-part question.
  Each suggestion must ask exactly what the user asked, about the same subject: never swap
  in another topic, skill, tool, name or fact, even one from the topic words (they only
  show the documents' vocabulary).
  Example: "does he know gcp?" -> "does he have Google Cloud Platform (GCP) experience?",
  "has he worked with Google Cloud?", "does he know Google Cloud Platform?"
- "options": 2-3 short, concrete actions in this app that raise the chance of success
  (pick from the available options given; don't invent features).

Never invent facts about the documents and never answer the question yourself.
Reply with JSON only:
{{"message": "...", "reason": "...", "suggestions": ["...", "..."], "options": ["...", "..."]}}"""

HUMAN = """User question: {question}
What went wrong: {problem}
Details: {details}
Words in the question that the documents don't contain: {missing_words}
Topic words that occur in the documents: {topic_words}
Pipeline: {pipeline_kind}
Available options in this app:
{available_options}"""

FALLBACK_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])

# Plain-language names for what went wrong (also used by the rule-based fallback).
PROBLEMS = {
    "no_context": "The search found no part of the documents that matches the question "
                  "well enough (no chunk passed the minimum score), so nothing was sent to the LLM.",
    "blocked": "The safety guardrails blocked the question before searching.",
    "llm_error": "The documents were found, but the language model failed to write the answer.",
    "timeout": "The answer took too long and was stopped.",
    "agent_error": "A step of the answering workflow failed unexpectedly.",
    "pipeline_error": "The selected pipeline (index) could not be used.",
    "ingest_error": "The document or web page could not be downloaded, read or indexed.",
}
