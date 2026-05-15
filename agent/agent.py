def run_agent_empty_response(query: str) -> str:
    """BUG: ignores the model output — always returns empty."""
    resp = llm.invoke([HumanMessage(content=query)])
    return resp.content