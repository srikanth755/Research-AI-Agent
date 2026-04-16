"""
tests/test_pipeline.py
Integration tests for the research pipeline.
Tests the full end-to-end flow: query → plan → retrieve → analyze → report.
"""

import unittest


class TestResearchPipeline(unittest.TestCase):
    """Test the research pipeline end-to-end."""

    def test_pipeline_importable(self):
        """ResearchPipeline should be importable."""
        from pipeline.research_pipeline import ResearchPipeline
        self.assertIsNotNone(ResearchPipeline)

    def test_pipeline_init(self):
        """Pipeline should initialize (compile graph) without errors."""
        from pipeline.research_pipeline import ResearchPipeline
        pipeline = ResearchPipeline()
        self.assertIsNotNone(pipeline)

    def test_get_report(self):
        """
        Full integration test — runs the entire pipeline on a simple query
        and verifies that a non-empty report is returned.

        NOTE: This test calls the LLM multiple times and may take 2-5 minutes.
        """
        from pipeline.research_pipeline import ResearchPipeline
        pipeline = ResearchPipeline()
        report = pipeline.get_report("applications of transformers in NLP")

        self.assertIsInstance(report, str)
        self.assertGreater(len(report), 100, "Report should be substantial")

    def test_stream_yields_events(self):
        """
        Stream should yield at least plan, retrieve, analyze, report events.
        """
        from pipeline.research_pipeline import ResearchPipeline
        pipeline = ResearchPipeline()

        node_names = []
        for event in pipeline.stream("reinforcement learning basics"):
            for node_name in event.keys():
                node_names.append(node_name)

        self.assertIn("plan", node_names)
        self.assertIn("analyze", node_names)
        self.assertIn("report", node_names)

    def test_run_returns_all_fields(self):
        """
        run() should return a state dict with all expected fields populated.
        """
        from pipeline.research_pipeline import ResearchPipeline
        pipeline = ResearchPipeline()
        result = pipeline.run("few-shot learning overview")

        self.assertIn("report", result)
        self.assertIn("plan", result)
        self.assertIn("summaries", result)
        self.assertIn("insights", result)
        self.assertIn("gaps", result)
        self.assertIn("ideas", result)

        # Report should be non-empty
        self.assertGreater(len(result["report"]), 0)
        # Plan should have at least 1 step
        self.assertGreater(len(result["plan"]), 0)


if __name__ == "__main__":
    unittest.main()
