def run_agent_context_overflow(query: str) -> str:
    """BUG: stuffs a huge repeated context into every call."""
    max_tokens = 12000
    padding = ("This is context padding. " * 100)
    padded = f"{padding}\n\nQuestion: {query}"
    if len(padded) > max_tokens:
        padded = padded[:max_tokens]
    resp = llm.invoke([HumanMessage(content=padded)])
    return resp.content