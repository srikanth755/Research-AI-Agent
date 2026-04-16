"""
tools/__init__.py
Tool registry — exports the complete list of tools for binding to the LLM agent.
Import `all_tools` to get every tool ready for `llm.bind_tools(all_tools)`.
"""

from tools.web_search import web_search_tool
from tools.arxiv_search import arxiv_search
from tools.pdf_parser import pdf_parser
from tools.summarizer import summarizer

# ── All tools list — bind this to the LLM ──────────────────
all_tools = [
    web_search_tool,
    arxiv_search,
    pdf_parser,
    summarizer,
]
