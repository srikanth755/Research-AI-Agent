"""
tools/web_search.py
Web search tool using Tavily API via LangChain's built-in wrapper.
Returns relevant web results (title, snippet, URL) for a given query.
"""

from langchain_community.tools.tavily_search import TavilySearchResults
from config.settings import TAVILY_MAX_RESULTS

# Tavily tool — ready to bind to the LLM agent
web_search_tool = TavilySearchResults(
    max_results=TAVILY_MAX_RESULTS,
    name="web_search",
    description=(
        "Search the web for current information on any topic. "
        "Returns a list of relevant results with title, snippet, and URL. "
        "Use this for finding articles, blog posts, and general web content."
    ),
)
