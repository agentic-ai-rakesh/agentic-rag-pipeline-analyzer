"""Turn a LangChain prompt template into the chat messages model_router.call() takes."""

ROLES = {"system": "system", "human": "user", "ai": "assistant"}


def prompt_messages(prompt, **values):
    """[{role, content}] from a ChatPromptTemplate filled with `values`."""
    return [{"role": ROLES[m.type], "content": m.content} for m in prompt.format_messages(**values)]
