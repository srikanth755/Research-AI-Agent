"""
memory/vector_store.py
Long-term memory using a vector store for semantic search.
Supports both local (FAISS, Chroma) and cloud (Pinecone) databases.
Uses the configured embedding provider (Ollama by default, OpenAI optional).
"""

from __future__ import annotations
import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config.settings import (
    VECTOR_STORE_TYPE,
    FAISS_INDEX_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    PINECONE_CLOUD,
    PINECONE_REGION,
    get_embeddings,
)


class VectorStoreMemory:
    """
    Long-term memory backed by a vector store.
    Stores document chunks as embeddings for semantic retrieval.

    Supported backends:
        - "faiss"    → Local, in-memory/on-disk (no credentials)
        - "chroma"   → Local, embedded SQLite (no credentials)
        - "pinecone" → Cloud-hosted (requires PINECONE_API_KEY)
    """

    def __init__(self):
        self._embeddings = get_embeddings()
        self._store = None
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

    # ── Store initialization ────────────────────────────────

    def _get_or_create_store(self):
        """Lazy-init: create the appropriate vector store backend."""
        if self._store is None:
            if VECTOR_STORE_TYPE == "pinecone":
                self._store = self._init_pinecone()
            elif VECTOR_STORE_TYPE == "chroma":
                self._store = self._init_chroma()
            else:
                self._store = self._init_faiss()
        return self._store

    def _init_faiss(self):
        """Initialize a local FAISS vector store."""
        from langchain_community.vectorstores import FAISS
        # Check if a saved index exists on disk
        if os.path.exists(FAISS_INDEX_PATH):
            return FAISS.load_local(
                FAISS_INDEX_PATH,
                self._embeddings,
                allow_dangerous_deserialization=True,
            )
        # Create a new empty store with a placeholder
        return FAISS.from_texts(["__init__"], self._embeddings)

    def _init_chroma(self):
        """Initialize a local Chroma vector store."""
        from langchain_chroma import Chroma
        return Chroma(
            embedding_function=self._embeddings,
            collection_name="research_memory",
        )

    def _init_pinecone(self):
        """Initialize a cloud-hosted Pinecone vector store."""
        from pinecone import Pinecone, ServerlessSpec
        from langchain_pinecone import PineconeVectorStore

        # Initialize Pinecone client
        pc = Pinecone(api_key=PINECONE_API_KEY)

        # Create the index if it doesn't exist
        existing_indexes = [idx.name for idx in pc.list_indexes()]
        if PINECONE_INDEX_NAME not in existing_indexes:
            # Determine embedding dimension by embedding a test string
            test_embedding = self._embeddings.embed_query("dimension test")
            dimension = len(test_embedding)

            pc.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=PINECONE_CLOUD,
                    region=PINECONE_REGION,
                ),
            )

        return PineconeVectorStore(
            index_name=PINECONE_INDEX_NAME,
            embedding=self._embeddings,
            pinecone_api_key=PINECONE_API_KEY,
        )

    # ── Core operations ─────────────────────────────────────

    def add_texts(self, texts: list[str], metadata_list: list[dict] | None = None) -> int:
        """
        Split texts into chunks, embed, and store them.
        Returns the number of chunks added.
        """
        documents = []
        for i, text in enumerate(texts):
            meta = metadata_list[i] if metadata_list and i < len(metadata_list) else {}
            documents.append(Document(page_content=text, metadata=meta))

        chunks = self._splitter.split_documents(documents)

        if not chunks:
            return 0

        store = self._get_or_create_store()
        store.add_documents(chunks)
        return len(chunks)

    def search(self, query: str, top_k: int = 5) -> list[Document]:
        """
        Semantic similarity search.
        Returns the top_k most relevant document chunks.
        """
        store = self._get_or_create_store()
        return store.similarity_search(query, k=top_k)

    def search_with_scores(self, query: str, top_k: int = 5) -> list[tuple[Document, float]]:
        """Semantic search returning documents with similarity scores."""
        store = self._get_or_create_store()
        return store.similarity_search_with_score(query, k=top_k)

    # ── Persistence (local stores only) ─────────────────────

    def save(self, path: str | None = None) -> None:
        """Persist to disk. Only applicable for FAISS (Chroma auto-persists, Pinecone is cloud)."""
        if self._store is None:
            return
        if VECTOR_STORE_TYPE == "faiss":
            save_path = path or FAISS_INDEX_PATH
            self._store.save_local(save_path)

    def load(self, path: str | None = None) -> None:
        """Load from disk. Only applicable for FAISS."""
        if VECTOR_STORE_TYPE == "faiss":
            load_path = path or FAISS_INDEX_PATH
            if os.path.exists(load_path):
                from langchain_community.vectorstores import FAISS
                self._store = FAISS.load_local(
                    load_path,
                    self._embeddings,
                    allow_dangerous_deserialization=True,
                )

    # ── Utility ─────────────────────────────────────────────

    def clear(self) -> None:
        """Reset the vector store. For Pinecone, this only resets the local reference."""
        self._store = None

    @property
    def is_initialized(self) -> bool:
        return self._store is not None

    @property
    def backend_type(self) -> str:
        """Returns 'local' or 'cloud' based on the configured store."""
        if VECTOR_STORE_TYPE == "pinecone":
            return "cloud"
        return "local"

    def __repr__(self) -> str:
        status = "initialized" if self.is_initialized else "empty"
        return (
            f"VectorStoreMemory(type={VECTOR_STORE_TYPE}, "
            f"backend={self.backend_type}, status={status})"
        )
