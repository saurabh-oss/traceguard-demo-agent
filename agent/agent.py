
# === agent/agent.py ===
...
def run_agent_no_limit(query: str) -> str:
    """BUG: no max_iterations guard — will hit LangGraph's default limit."""
    g = StateGraph(AgentState)
    g.add_node("model", call_model)
    g.add_node("tools", call_tools)
    g.set_entry_point("model")
    g.add_conditional_edges("model", should_continue, {"tools": "tools", END: END})
    g.add_edge("tools", "model", max_iterations=10)
    agent = g.compile()
    result = agent.invoke(
        {"messages": [HumanMessage(content=query)]},
        {"recursion_limit": 12},
    )
    return result["messages"][-1].content
...