# === agent/agent.py ===
"""
Demo LangGraph agent for TraceGuard AI monitoring.

Contains both a working agent and intentionally buggy variants
that exhibit each failure type in TraceGuard's taxonomy.
"""
import os
from typing import Annotated, TypedDict
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)


# ── Tools ──────────────────────────────────────────────────────────────────

@tool
def search_web(query: str) -> str:
    """Search the web for information about a topic."""
    results = {
        "python asyncio": "asyncio is Python's built-in async I/O library, introduced in Python 3.4.",
        "langchain": "LangChain is a framework for building LLM applications.",
        "langgraph": "LangGraph is a library for building stateful multi-actor applications with LLMs.",
    }
    for key, val in results.items():
        if key in query.lower():
            return val
    # If query contains multiple keywords, try to find a match for each keyword
    keywords = query.lower().split()
    for keyword in keywords:
        for key, val in results.items():
            if keyword in key:
                return val
    return f"No results found for: {query}"


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression. Input must be a valid Python expression."""
    try:
        allowed = set("0123456789+-*/()., ")
        if not all(c in allowed for c in expression):
            return "Error: invalid characters in expression"
        result = eval(expression, {"__builtins__": {}})  # noqa: S307
        return str(result)
    except Exception as e:
        return f"Error: {e}"


@tool
def get_weather(city: str) -> str:
    """Get current weather for a city."""
    weather = {
        "london": "15°C, partly cloudy",
        "new york": "22°C, sunny",
        "tokyo": "28°C, humid",
    }
    return weather.get(city.lower(), f"Weather data unavailable for {city}")


tools = [search_web, calculate, get_weather]
llm_with_tools = llm.bind_tools(tools)


# ── Agent state ────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ── Graph nodes ────────────────────────────────────────────────────────────

def call_model(state: AgentState) -> AgentState:
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def call_tools(state: AgentState) -> AgentState:
    last = state["messages"][-1]
    results = []
    for call in last.tool_calls:
        tool_map = {t.name: t for t in tools}
        t = tool_map.get(call["name"])
        if t:
            output = t.invoke(call["args"])
        else:
            output = f"Unknown tool: {call['name']}"
        results.append(ToolMessage(content=str(output), tool_call_id=call["id"]))
    return {"messages": results}


def should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END


# ── Working agent ──────────────────────────────────────────────────────────

def build_agent(max_iterations: int = 10):
    g = StateGraph(AgentState)
    g.add_node("model", call_model)
    g.add_node("tools", call_tools)
    g.set_entry_point("model")
    g.add_conditional_edges("model", should_continue, {"tools": "tools", END: END})
    g.add_edge("tools", "model")
    return g.compile()


def run_agent(query: str) -> str:
    agent = build_agent()
    result = agent.invoke({"messages": [HumanMessage(content=query)]})
    return result["messages"][-1].content


# ── Buggy agents (trigger TraceGuard failure types) ────────────────────────

def run_agent_no_limit(query: str) -> str:
    """BUG: no max_iterations guard — will hit LangGraph's default limit."""
    g = StateGraph(AgentState)
    g.add_node("model", call_model)
    g.add_node("tools", call_tools)
    g.set_entry_point("model")
    g.add_conditional_edges("model", lambda s: "tools", {"tools": "tools"})
    g.add_edge("tools", "model")
    agent = g.compile()
    result = agent.invoke(
        {"messages": [HumanMessage(content=query)]},
        {"recursion_limit": 12},
    )
    return result["messages"][-1].content


def run_agent_hallucination(query: str) -> str:
    """BUG: no grounding instruction, model likely to fabricate."""
    bare_llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=1.0,
    )
    resp = bare_llm.invoke([HumanMessage(content=query)])
    return resp.content


def run_agent_context_overflow(query: str) -> str:
    """BUG: stuffs a huge repeated context into every call."""
    padding = ("This is context padding. " * 3000)
    padded = f"{padding}\n\nQuestion: {query}"
    resp = llm.invoke([HumanMessage(content=padded)])
    return resp.content


def run_agent_empty_response(query: str) -> str:
    """BUG: ignores the model output — always returns empty."""
    llm.invoke([HumanMessage(content=query)])
    return ""