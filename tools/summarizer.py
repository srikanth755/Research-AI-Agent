"""
tools/summarizer.py
Summarization tool using LangChain LLM chain with the @tool decorator.
Takes a long text and produces a concise summary.
Uses the centralized get_llm() factory — works with Ollama or OpenAI.
"""

from langchain_core.tools import tool
from config.settings import get_llm
from config.prompts import SUMMARIZER_PROMPT


@tool
def summarizer(text: str) -> str:
    """Summarize a long piece of text into a concise summary.
    Preserves key findings, methodologies, and conclusions.
    Use this after extracting text from papers or articles."""

    llm = get_llm()
    chain = SUMMARIZER_PROMPT | llm

    # If text is short enough, summarize directly
    max_input_length = 12000  # characters — stay within context window

    if len(text) <= max_input_length:
        response = chain.invoke({"text": text})
        return response.content

    # Map-reduce: summarize chunks, then summarize the summaries
    chunks = [text[i:i + max_input_length] for i in range(0, len(text), max_input_length)]

    chunk_summaries = []
    for i, chunk in enumerate(chunks[:6], 1):  # cap at 6 chunks
        response = chain.invoke({"text": chunk})
        chunk_summaries.append(f"Part {i}: {response.content}")

    # Reduce — combine chunk summaries into a final summary
    combined = "\n\n".join(chunk_summaries)
    final_response = chain.invoke({"text": combined})

    return final_response.content
