"""
agent/graph.py
LangGraph StateGraph definition — wires the nodes together
with edges and conditional routing to form the research agent.
"""

from langgraph.graph import StateGraph, END

from agent.state import AgentState
from agent.nodes import (
    plan_node,
    retrieve_node,
    analyze_node,
    report_node,
    should_continue_retrieval,
)
from config.settings import AGENT_MAX_ITERATIONS


def build_research_graph() -> StateGraph:
    """
    Constructs the LangGraph StateGraph for the research agent.

    Graph flow:
        START → plan → retrieve ⟲ (loop until all steps done) → analyze → report → END

    Returns:
        A compiled LangGraph graph ready to invoke/stream.
    """
    graph = StateGraph(AgentState)

    # ── Add nodes ───────────────────────────────────────────
    graph.add_node("plan", plan_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("analyze", analyze_node)
    graph.add_node("report", report_node)

    # ── Add edges ───────────────────────────────────────────
    # START → plan
    graph.set_entry_point("plan")

    # plan → retrieve (always)
    graph.add_edge("plan", "retrieve")

    # retrieve → conditional: loop back or proceed to analyze
    graph.add_conditional_edges(
        "retrieve",
        should_continue_retrieval,
        {
            "retrieve": "retrieve",   # more steps → loop back
            "analyze": "analyze",     # all steps done → analyze
        },
    )

    # analyze → report (always)
    graph.add_edge("analyze", "report")

    # report → END
    graph.add_edge("report", END)

    return graph


def compile_research_graph():
    """
    Builds and compiles the research graph with recursion limit.

    Returns:
        A compiled graph (CompiledGraph) that can be invoked with:
            result = compiled.invoke({"query": "...", ...})
        or streamed with:
            for event in compiled.stream({"query": "...", ...}):
                print(event)
    """
    graph = build_research_graph()
    return graph.compile()


# ── Default initial state ───────────────────────────────────

def get_initial_state(query: str) -> AgentState:
    """
    Creates the initial state dict to invoke the graph with.
    Usage: compiled_graph.invoke(get_initial_state("my research topic"))
    """
    return {
        "messages": [],
        "query": query,
        "plan": [],
        "documents": [],
        "summaries": "",
        "insights": "",
        "gaps": "",
        "ideas": "",
        "report": "",
        "step": 0,
    }
