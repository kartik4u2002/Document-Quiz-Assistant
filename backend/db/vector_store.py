"""
FAISS vector store manager.
Handles creating, loading, saving, and querying per-document FAISS indexes.
"""

import os
import shutil
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from backend.config import settings


class VectorStoreManager:
    """Manages per-document FAISS vector stores."""

    def __init__(self):
        self._embeddings: Optional[HuggingFaceEmbeddings] = None
        self._index_dir = Path(settings.FAISS_INDEX_DIR)
        self._index_dir.mkdir(parents=True, exist_ok=True)

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """Lazy-load the embedding model."""
        if self._embeddings is None:
            self._embeddings = HuggingFaceEmbeddings(
                model_name=settings.EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embeddings

    def _get_index_path(self, doc_id: str) -> Path:
        """Get the directory path for a document's FAISS index."""
        return self._index_dir / doc_id

    def index_exists(self, doc_id: str) -> bool:
        """Check if a FAISS index exists for the given document ID."""
        index_path = self._get_index_path(doc_id)
        return (index_path / "index.faiss").exists()

    def create_index(self, doc_id: str, chunks: List[Document]) -> None:
        """
        Create a FAISS index from document chunks and save it to disk.

        Args:
            doc_id: Unique identifier for the document.
            chunks: List of LangChain Document objects (text chunks).
        """
        if not chunks:
            raise ValueError("Cannot create index from empty chunk list.")

        index_path = self._get_index_path(doc_id)
        index_path.mkdir(parents=True, exist_ok=True)

        vector_store = FAISS.from_documents(chunks, self.embeddings)
        vector_store.save_local(str(index_path))

    def load_index(self, doc_id: str) -> FAISS:
        """
        Load a FAISS index from disk.

        Args:
            doc_id: Unique identifier for the document.

        Returns:
            FAISS vector store instance.

        Raises:
            FileNotFoundError: If no index exists for the document.
        """
        index_path = self._get_index_path(doc_id)

        if not self.index_exists(doc_id):
            raise FileNotFoundError(
                f"No FAISS index found for document: {doc_id}"
            )

        return FAISS.load_local(
            str(index_path),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )

    def similarity_search(
        self, doc_id: str, query: str, k: int = None
    ) -> List[Document]:
        """
        Perform similarity search on a document's FAISS index.

        Args:
            doc_id: Document identifier.
            query: Search query string.
            k: Number of top results to return.

        Returns:
            List of most relevant Document chunks.
        """
        if k is None:
            k = settings.RETRIEVAL_TOP_K

        vector_store = self.load_index(doc_id)
        results = vector_store.similarity_search(query, k=k)
        return results

    def delete_index(self, doc_id: str) -> bool:
        """
        Delete a document's FAISS index from disk.

        Args:
            doc_id: Document identifier.

        Returns:
            True if deleted, False if not found.
        """
        index_path = self._get_index_path(doc_id)
        if index_path.exists():
            shutil.rmtree(str(index_path))
            return True
        return False


# Singleton instance
vector_store_manager = VectorStoreManager()
