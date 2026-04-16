"""
config/settings.py
Centralized configuration for the Autonomous Research Agent.
Loads environment variables and defines model/tool defaults.
Supports Ollama (default) and OpenAI as LLM providers.
"""

import os
from dotenv import load_dotenv

# ── Load .env file ──────────────────────────────────────────
load_dotenv()

# ── LLM Provider ───────────────────────────────────────────
# Options: "ollama" (default, free, local) or "openai" (cloud, paid)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")

# ── Ollama Configuration ───────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# ── OpenAI Configuration ──────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ── Embedding Configuration ────────────────────────────────
# Options: "ollama" or "openai"
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "ollama")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# ── Tavily (Web Search) ───────────────────────────────────
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# ── LLM Parameters ─────────────────────────────────────────
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "4096"))

# ── Agent Configuration ────────────────────────────────────
AGENT_MAX_ITERATIONS = 10      # Max ReAct loop iterations (recursion limit)

# ── Tool Configuration ─────────────────────────────────────
TAVILY_MAX_RESULTS = 5         # Number of web search results to return
ARXIV_MAX_RESULTS = 5          # Number of ArXiv papers to fetch

# ── Vector Store Configuration ──────────────────────────────
# Options: "faiss" (local), "chroma" (local), "pinecone" (cloud)
VECTOR_STORE_TYPE = os.getenv("VECTOR_STORE_TYPE", "faiss")
FAISS_INDEX_PATH = "faiss_index"
CHUNK_SIZE = 1000              # Text chunk size for splitting documents
CHUNK_OVERLAP = 200            # Overlap between chunks

# ── Pinecone Configuration (cloud) ─────────────────────────
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "research-agent")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")       # aws, gcp, azure
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")


# ── LLM Factory ─────────────────────────────────────────────
def get_llm(temperature: float | None = None):
    """
    Returns the configured LLM instance based on LLM_PROVIDER.
    - "ollama" → ChatOllama (local, free)
    - "openai" → ChatOpenAI (cloud, paid)
    """
    temp = temperature if temperature is not None else LLM_TEMPERATURE

    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=OPENAI_MODEL,
            temperature=temp,
            max_tokens=LLM_MAX_TOKENS,
            api_key=OPENAI_API_KEY,
        )
    else:
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=temp,
        )


# ── Embeddings Factory ──────────────────────────────────────
def get_embeddings():
    """
    Returns the configured embeddings instance based on EMBEDDING_PROVIDER.
    - "ollama" → OllamaEmbeddings (local, free)
    - "openai" → OpenAIEmbeddings (cloud, paid)
    """
    if EMBEDDING_PROVIDER == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model=OPENAI_EMBEDDING_MODEL,
            api_key=OPENAI_API_KEY,
        )
    else:
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(
            model=OLLAMA_EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL,
        )


# ── Validation ──────────────────────────────────────────────
def validate_config():
    """Raise an error if required config is missing for the selected provider."""
    errors = []

    if LLM_PROVIDER == "openai" and not OPENAI_API_KEY:
        errors.append("OPENAI_API_KEY (required when LLM_PROVIDER=openai)")

    if EMBEDDING_PROVIDER == "openai" and not OPENAI_API_KEY:
        errors.append("OPENAI_API_KEY (required when EMBEDDING_PROVIDER=openai)")

    if VECTOR_STORE_TYPE == "pinecone" and not PINECONE_API_KEY:
        errors.append("PINECONE_API_KEY (required when VECTOR_STORE_TYPE=pinecone)")

    if not TAVILY_API_KEY:
        errors.append("TAVILY_API_KEY")

    if errors:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(errors)}. "
            "Please set them in your .env file."
        )
