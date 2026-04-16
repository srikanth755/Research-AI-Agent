"""
tools/pdf_parser.py
PDF parser tool using the @tool decorator.
Downloads a PDF from a URL and extracts text content, split into chunks.
"""

import os
import tempfile
import requests
import fitz  # PyMuPDF
from langchain_core.tools import tool
from config.settings import CHUNK_SIZE, CHUNK_OVERLAP


def _download_pdf(url: str) -> str:
    """Download a PDF from a URL to a temporary file. Returns the file path."""
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    tmp.write(response.content)
    tmp.close()
    return tmp.name


def _extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF file using PyMuPDF."""
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


@tool
def pdf_parser(pdf_url: str) -> str:
    """Download and extract text from a PDF given its URL.
    Returns the extracted text split into chunks.
    Use this to read the full content of research papers or documents."""

    tmp_path = None
    try:
        # Download
        tmp_path = _download_pdf(pdf_url)

        # Extract text
        full_text = _extract_text_from_pdf(tmp_path)

        if not full_text.strip():
            return "Could not extract text from the PDF (might be scanned/image-based)."

        # Chunk the text
        chunks = _chunk_text(full_text)

        # Return first few chunks to stay within token limits
        max_chunks = 5
        output_chunks = chunks[:max_chunks]
        result = f"Extracted {len(chunks)} chunks from PDF. Showing first {len(output_chunks)}:\n\n"
        for i, chunk in enumerate(output_chunks, 1):
            result += f"--- Chunk {i} ---\n{chunk}\n\n"

        if len(chunks) > max_chunks:
            result += f"... and {len(chunks) - max_chunks} more chunks (stored in memory)."

        return result

    except requests.RequestException as e:
        return f"Failed to download PDF: {e}"
    except Exception as e:
        return f"Failed to parse PDF: {e}"
    finally:
        # Clean up temp file
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
