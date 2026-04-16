"""
pipeline/research_pipeline.py
End-to-end research pipeline.
Compiles the LangGraph agent and provides run/stream interfaces.
"""

from __future__ import annotations

from agent.graph import compile_research_graph, get_initial_state
from config.settings import AGENT_MAX_ITERATIONS, validate_config


class ResearchPipeline:
    """
    High-level interface for running the research agent.

    Usage:
        pipeline = ResearchPipeline()
        result = pipeline.run("Few-shot learning in medical imaging")
        print(result["report"])
    """

    def __init__(self):
        validate_config()
        self._graph = compile_research_graph()

    def run(self, query: str) -> dict:
        """
        Execute a full research session synchronously.

        Args:
            query: The research topic to investigate.

        Returns:
            Final AgentState dict with all fields populated:
            - report:    final structured Markdown report
            - summaries: condensed research summaries
            - insights:  extracted key insights
            - gaps:      identified research gaps
            - ideas:     proposed novel directions
            - plan:      the sub-tasks that were executed
            - documents: raw retrieved content
        """
        initial_state = get_initial_state(query)
        final_state = self._graph.invoke(
            initial_state,
            config={"recursion_limit": AGENT_MAX_ITERATIONS * 2},
        )
        return final_state

    def stream(self, query: str):
        """
        Execute a research session with streaming — yields state updates
        after each node completes.

        Args:
            query: The research topic to investigate.

        Yields:
            dict: State updates from each node in the graph.
                  Each yielded dict has the node name as key and
                  the partial state update as value.

        Example:
            pipeline = ResearchPipeline()
            for event in pipeline.stream("quantum computing"):
                for node_name, state_update in event.items():
                    print(f"[{node_name}] completed")
        """
        initial_state = get_initial_state(query)
        for event in self._graph.stream(
            initial_state,
            config={"recursion_limit": AGENT_MAX_ITERATIONS * 2},
        ):
            yield event

    def get_report(self, query: str) -> str:
        """
        Convenience method — runs the full pipeline and returns
        only the final report as a string.

        Args:
            query: The research topic to investigate.

        Returns:
            The final structured Markdown report.
        """
        result = self.run(query)
        return result.get("report", "No report generated.")

    def stream_with_progress(self, query: str):
        """
        Stream with human-readable progress messages.

        Yields:
            tuple[str, str]: (node_name, progress_message)
        """
        node_labels = {
            "plan": "📋 Planning research steps...",
            "retrieve": "🔍 Retrieving information...",
            "analyze": "🧠 Analyzing findings...",
            "report": "📝 Generating final report...",
        }

        for event in self.stream(query):
            for node_name, state_update in event.items():
                label = node_labels.get(node_name, f"⚙️ {node_name}...")

                # Add step detail for retrieve node
                if node_name == "retrieve" and "step" in state_update:
                    plan = state_update.get("plan", [])
                    step = state_update.get("step", 0)
                    total = len(plan) if plan else "?"
                    label = f"🔍 Retrieving — step {step}/{total}"

                yield node_name, label, state_update
