"""
tests/test_agent.py
Unit tests for the agent module — state, nodes, and graph.
"""

import unittest


class TestAgentState(unittest.TestCase):
    """Test the AgentState TypedDict."""

    def test_state_import(self):
        """AgentState should be importable."""
        from agent.state import AgentState
        self.assertIsNotNone(AgentState)

    def test_state_has_required_fields(self):
        """AgentState should have all expected fields."""
        from agent.state import AgentState
        expected_fields = [
            "messages", "query", "plan", "documents",
            "summaries", "insights", "gaps", "ideas",
            "report", "step",
        ]
        for field in expected_fields:
            self.assertIn(field, AgentState.__annotations__)


class TestNodes(unittest.TestCase):
    """Test individual graph node functions."""

    def test_nodes_importable(self):
        """All node functions should be importable."""
        from agent.nodes import (
            plan_node,
            retrieve_node,
            analyze_node,
            report_node,
            should_continue_retrieval,
        )
        self.assertTrue(callable(plan_node))
        self.assertTrue(callable(retrieve_node))
        self.assertTrue(callable(analyze_node))
        self.assertTrue(callable(report_node))
        self.assertTrue(callable(should_continue_retrieval))

    def test_should_continue_retrieval_more_steps(self):
        """Should return 'retrieve' when there are remaining plan steps."""
        from agent.nodes import should_continue_retrieval
        state = {"step": 1, "plan": ["step1", "step2", "step3"]}
        self.assertEqual(should_continue_retrieval(state), "retrieve")

    def test_should_continue_retrieval_done(self):
        """Should return 'analyze' when all plan steps are completed."""
        from agent.nodes import should_continue_retrieval
        state = {"step": 3, "plan": ["step1", "step2", "step3"]}
        self.assertEqual(should_continue_retrieval(state), "analyze")

    def test_plan_node(self):
        """plan_node should return plan steps and set step to 0."""
        from agent.nodes import plan_node
        state = {
            "messages": [],
            "query": "Few-shot learning in medical imaging",
            "plan": [],
            "documents": [],
            "summaries": "",
            "insights": "",
            "gaps": "",
            "ideas": "",
            "report": "",
            "step": 0,
        }
        result = plan_node(state)
        self.assertIn("plan", result)
        self.assertIsInstance(result["plan"], list)
        self.assertGreater(len(result["plan"]), 0)
        self.assertEqual(result["step"], 0)


class TestGraph(unittest.TestCase):
    """Test the LangGraph construction."""

    def test_build_graph(self):
        """Graph should build without errors."""
        from agent.graph import build_research_graph
        graph = build_research_graph()
        self.assertIsNotNone(graph)

    def test_compile_graph(self):
        """Graph should compile without errors."""
        from agent.graph import compile_research_graph
        compiled = compile_research_graph()
        self.assertIsNotNone(compiled)

    def test_get_initial_state(self):
        """Initial state should have all required fields."""
        from agent.graph import get_initial_state
        state = get_initial_state("test query")
        self.assertEqual(state["query"], "test query")
        self.assertEqual(state["plan"], [])
        self.assertEqual(state["step"], 0)
        self.assertEqual(state["report"], "")


if __name__ == "__main__":
    unittest.main()
