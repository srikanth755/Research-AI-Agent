"""
agent/nodes.py
LangGraph node functions — each node reads from and writes to AgentState.
Nodes: plan_node, retrieve_node, analyze_node, report_node
"""

from __future__ import annotations
from langchain_core.messages import HumanMessage, SystemMessage

from agent.state import AgentState
from config.settings import get_llm
from config.prompts import (
    PLANNER_PROMPT,
    INSIGHT_PROMPT,
    GAP_PROMPT,
    IDEA_PROMPT,
    REPORT_PROMPT,
)
from tools import all_tools
from memory.vector_store import VectorStoreMemory
from memory.short_term import ShortTermMemory

# ── Shared instances (created once, reused across nodes) ────
_vector_store = VectorStoreMemory()
_short_term = ShortTermMemory()


# ════════════════════════════════════════════════════════════
#  NODE 1: PLAN — Break the query into research sub-tasks
# ════════════════════════════════════════════════════════════

def plan_node(state: AgentState) -> dict:
    """
    Takes the user query and generates an ordered list of
    research sub-tasks using the LLM.
    """
    llm = get_llm()
    query = state["query"]

    # Generate plan via the planner prompt
    chain = PLANNER_PROMPT | llm
    response = chain.invoke({"query": query})

    # Parse numbered list from LLM response
    plan_text = response.content
    plan_steps = []
    for line in plan_text.strip().split("\n"):
        line = line.strip()
        if line and line[0].isdigit():
            # Remove the number prefix (e.g., "1. ", "2) ")
            clean = line.lstrip("0123456789").lstrip(".)")
            clean = clean.strip()
            if clean:
                plan_steps.append(clean)

    # Fallback: if parsing fails, use the whole response as one step
    if not plan_steps:
        plan_steps = [plan_text.strip()]

    _short_term.add(plan_text, entry_type="plan")

    return {
        "plan": plan_steps,
        "step": 0,
        "messages": [HumanMessage(content=f"Research plan created with {len(plan_steps)} steps.")],
    }


# ════════════════════════════════════════════════════════════
#  NODE 2: RETRIEVE — Execute the current plan step using tools
# ════════════════════════════════════════════════════════════

def retrieve_node(state: AgentState) -> dict:
    """
    Executes the current plan step by calling the LLM with tools bound.
    The LLM decides which tool(s) to use based on the step description.
    """
    llm = get_llm()
    plan = state["plan"]
    step = state.get("step", 0)
    query = state["query"]
    documents = list(state.get("documents", []))

    if step >= len(plan):
        return {"messages": [HumanMessage(content="All plan steps completed.")]}

    current_step = plan[step]

    # Bind tools to LLM and let it decide which to call
    llm_with_tools = llm.bind_tools(all_tools)

    system_msg = SystemMessage(content=(
        f"You are a research assistant. Your current task is:\n"
        f"'{current_step}'\n\n"
        f"The overall research topic is: '{query}'\n\n"
        f"Use the available tools to complete this task. "
        f"Call the most appropriate tool(s) and return the results."
    ))

    response = llm_with_tools.invoke([system_msg])

    # If the LLM made tool calls, execute them
    tool_results = []
    if response.tool_calls:
        tool_map = {t.name: t for t in all_tools}
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            if tool_name in tool_map:
                try:
                    result = tool_map[tool_name].invoke(tool_args)
                    tool_results.append(str(result))
                    _short_term.add(
                        f"Tool '{tool_name}' returned: {str(result)[:500]}...",
                        entry_type="tool_result",
                    )
                except Exception as e:
                    tool_results.append(f"Tool '{tool_name}' failed: {e}")
    else:
        # LLM responded with text instead of tool calls
        tool_results.append(response.content)

    # Accumulate documents
    documents.extend(tool_results)

    # Store in vector memory for semantic retrieval later
    if tool_results:
        _vector_store.add_texts(tool_results, [{"step": current_step}] * len(tool_results))

    return {
        "documents": documents,
        "step": step + 1,
        "messages": [HumanMessage(content=f"Step {step + 1}/{len(plan)} completed: {current_step}")],
    }


# ════════════════════════════════════════════════════════════
#  NODE 3: ANALYZE — Summarize, extract insights, identify gaps
# ════════════════════════════════════════════════════════════

def analyze_node(state: AgentState) -> dict:
    """
    Analyzes all collected documents:
    1. Summarizes the combined findings
    2. Extracts key insights
    3. Identifies research gaps
    4. Proposes novel ideas
    """
    llm = get_llm()
    query = state["query"]
    documents = state.get("documents", [])

    if not documents:
        return {
            "summaries": "No documents were retrieved.",
            "insights": "No insights available.",
            "gaps": "No gaps identified.",
            "ideas": "No ideas generated.",
            "messages": [HumanMessage(content="Analysis skipped — no documents found.")],
        }

    # Combine all documents (truncate if too long)
    combined_docs = "\n\n---\n\n".join(documents)
    max_context = 15000  # character limit for LLM context
    if len(combined_docs) > max_context:
        combined_docs = combined_docs[:max_context] + "\n\n[...truncated...]"

    # Retrieve relevant context from vector store
    relevant_chunks = _vector_store.search(query, top_k=5)
    vector_context = "\n".join([chunk.page_content for chunk in relevant_chunks])

    full_context = combined_docs
    if vector_context:
        full_context += f"\n\n--- Additional Context from Memory ---\n{vector_context}"

    # Step 1: Summarize
    summarize_chain = PLANNER_PROMPT | llm  # Reuse planner format for summary
    from config.prompts import SUMMARIZER_PROMPT
    summary_chain = SUMMARIZER_PROMPT | llm
    summary_response = summary_chain.invoke({"text": full_context})
    summaries = summary_response.content

    # Step 2: Extract insights
    insight_chain = INSIGHT_PROMPT | llm
    insights_response = insight_chain.invoke({"summaries": summaries})
    insights = insights_response.content

    # Step 3: Identify gaps
    gap_chain = GAP_PROMPT | llm
    gaps_response = gap_chain.invoke({"summaries": summaries, "insights": insights})
    gaps = gaps_response.content

    # Step 4: Generate ideas
    idea_chain = IDEA_PROMPT | llm
    ideas_response = idea_chain.invoke({
        "gaps": gaps,
        "insights": insights,
        "summaries": summaries,
    })
    ideas = ideas_response.content

    _short_term.add(summaries, entry_type="observation", metadata={"phase": "summary"})
    _short_term.add(insights, entry_type="thought", metadata={"phase": "insights"})
    _short_term.add(gaps, entry_type="thought", metadata={"phase": "gaps"})
    _short_term.add(ideas, entry_type="thought", metadata={"phase": "ideas"})

    return {
        "summaries": summaries,
        "insights": insights,
        "gaps": gaps,
        "ideas": ideas,
        "messages": [HumanMessage(content="Analysis complete — summaries, insights, gaps, and ideas generated.")],
    }


# ════════════════════════════════════════════════════════════
#  NODE 4: REPORT — Generate the final structured report
# ════════════════════════════════════════════════════════════

def report_node(state: AgentState) -> dict:
    """
    Compiles all analysis results into a final structured
    Markdown report.
    """
    llm = get_llm()

    report_chain = REPORT_PROMPT | llm
    response = report_chain.invoke({
        "query": state["query"],
        "summaries": state.get("summaries", "No summaries available."),
        "insights": state.get("insights", "No insights available."),
        "gaps": state.get("gaps", "No gaps identified."),
        "ideas": state.get("ideas", "No ideas generated."),
    })

    report = response.content
    _short_term.add(report, entry_type="observation", metadata={"phase": "report"})

    return {
        "report": report,
        "messages": [HumanMessage(content="Final research report generated.")],
    }


# ════════════════════════════════════════════════════════════
#  CONDITIONAL EDGE: Should we retrieve more or move to analysis?
# ════════════════════════════════════════════════════════════

def should_continue_retrieval(state: AgentState) -> str:
    """
    Decides whether to loop back to retrieve_node or proceed to analyze_node.
    Returns "retrieve" if there are more plan steps, "analyze" otherwise.
    """
    step = state.get("step", 0)
    plan = state.get("plan", [])

    if step < len(plan):
        return "retrieve"
    return "analyze"
