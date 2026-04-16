"""
tests/test_tools.py
Unit tests for the tools module.
Tests tool existence, schema, and basic invocation.
"""

import unittest


class TestToolRegistry(unittest.TestCase):
    """Test that all tools are properly registered."""

    def test_all_tools_importable(self):
        """All tools should be importable from the registry."""
        from tools import all_tools
        self.assertIsInstance(all_tools, list)
        self.assertEqual(len(all_tools), 4)

    def test_tool_names(self):
        """Each tool should have a name attribute."""
        from tools import all_tools
        names = [t.name for t in all_tools]
        self.assertIn("web_search", names)
        self.assertIn("arxiv_search", names)
        self.assertIn("pdf_parser", names)
        self.assertIn("summarizer", names)

    def test_tool_descriptions(self):
        """Each tool should have a non-empty description."""
        from tools import all_tools
        for tool in all_tools:
            self.assertTrue(
                len(tool.description) > 0,
                f"Tool '{tool.name}' has no description",
            )


class TestArxivSearch(unittest.TestCase):
    """Test the ArXiv search tool."""

    def test_arxiv_search_returns_results(self):
        """ArXiv search should return formatted paper results."""
        from tools.arxiv_search import arxiv_search
        result = arxiv_search.invoke("few-shot learning")
        self.assertIsInstance(result, str)
        self.assertIn("Title", result)

    def test_arxiv_search_no_results(self):
        """ArXiv search with nonsense query should handle gracefully."""
        from tools.arxiv_search import arxiv_search
        result = arxiv_search.invoke("xyzzy12345nonsensequery67890")
        self.assertIsInstance(result, str)


class TestPdfParser(unittest.TestCase):
    """Test the PDF parser tool."""

    def test_pdf_parser_invalid_url(self):
        """PDF parser should handle invalid URLs gracefully."""
        from tools.pdf_parser import pdf_parser
        result = pdf_parser.invoke("https://invalid-url-that-does-not-exist.com/paper.pdf")
        self.assertIn("Failed", result)


class TestSummarizer(unittest.TestCase):
    """Test the summarizer tool (requires OPENAI_API_KEY)."""

    def test_summarizer_short_text(self):
        """Summarizer should handle short text."""
        from tools.summarizer import summarizer
        text = (
            "Machine learning is a subset of artificial intelligence that "
            "focuses on building systems that learn from data. It includes "
            "supervised learning, unsupervised learning, and reinforcement learning."
        )
        result = summarizer.invoke(text)
        self.assertIsInstance(result, str)
        self.assertTrue(len(result) > 0)


if __name__ == "__main__":
    unittest.main()
