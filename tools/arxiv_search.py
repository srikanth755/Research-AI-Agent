"""
tools/arxiv_search.py
ArXiv search tool using the @tool decorator.
Fetches research papers from ArXiv by query — returns titles, abstracts, and PDF links.
"""

import arxiv
from langchain_core.tools import tool
from config.settings import ARXIV_MAX_RESULTS


@tool
def arxiv_search(query: str) -> str:
    """Search ArXiv for academic research papers on a given topic.
    Returns paper titles, abstracts, and PDF links.
    Use this when you need to find scientific or academic papers."""

    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=ARXIV_MAX_RESULTS,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    results = []
    for paper in client.results(search):
        results.append(
            f"**Title:** {paper.title}\n"
            f"**Authors:** {', '.join(a.name for a in paper.authors[:3])}\n"
            f"**Published:** {paper.published.strftime('%Y-%m-%d')}\n"
            f"**Abstract:** {paper.summary[:500]}...\n"
            f"**PDF Link:** {paper.pdf_url}\n"
            f"---"
        )

    if not results:
        return f"No papers found for query: '{query}'"

    return f"Found {len(results)} papers:\n\n" + "\n\n".join(results)
