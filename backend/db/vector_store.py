"""
Qdrant vector database manager.
Handles creating, querying, and deleting document embeddings in a production-grade
Qdrant vector database. Uses a single collection with doc_id filtering (Option B).
"""

import logging
import uuid
from typing import List, Optional

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models


from backend.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BATCH_SIZE = 100  # Number of points to upsert per batch


class VectorDBManager:
    """
    Manages document embeddings in a Qdrant vector database.

    Design: Single collection with a `doc_id` payload field for per-document
    filtering (Option B). This is more scalable than one collection per document
    because it avoids collection proliferation and simplifies administration.

    Attributes:
        _client: Qdrant client connected to the database.
        _collection_name: Name of the Qdrant collection to use.
        _embeddings: Lazy-loaded HuggingFace embedding model.
        _vector_size: Dimensionality of the embedding vectors.
    """

    def __init__(self):
        """Initialize manager state. Qdrant connection is lazy (on first use)."""
        self._embeddings: Optional[HuggingFaceEmbeddings] = None
        self._client: Optional[QdrantClient] = None
        self._collection_name = settings.QDRANT_COLLECTION_NAME
        self._vector_size: Optional[int] = None

    @property
    def client(self) -> QdrantClient:
        """Lazy-connect to Qdrant on first use so the server can start without it."""
        if self._client is None:
            try:
                self._client = QdrantClient(
                    host=settings.QDRANT_HOST,
                    port=settings.QDRANT_PORT,
                    timeout=30,
                )
                logger.info(
                    "Connected to Qdrant at %s:%s",
                    settings.QDRANT_HOST,
                    settings.QDRANT_PORT,
                )
            except Exception as e:
                logger.error("Failed to connect to Qdrant: %s", e)
                raise ConnectionError(
                    f"Cannot connect to Qdrant at "
                    f"{settings.QDRANT_HOST}:{settings.QDRANT_PORT}. "
                    f"Ensure the Qdrant server is running. Error: {e}"
                ) from e
        return self._client

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """Lazy-load the HuggingFace embedding model."""
        if self._embeddings is None:
            self._embeddings = HuggingFaceEmbeddings(
                model_name=settings.EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embeddings

    @property
    def vector_size(self) -> int:
        """Get the embedding vector dimensionality (cached after first call)."""
        if self._vector_size is None:
            # Embed a short probe string to determine vector size
            sample_vector = self.embeddings.embed_query("dimension probe")
            self._vector_size = len(sample_vector)
            logger.info("Detected embedding vector size: %d", self._vector_size)
        assert self._vector_size is not None
        return self._vector_size

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def _ensure_collection(self) -> None:
        """
        Create the Qdrant collection if it does not already exist.
        Uses cosine distance (appropriate for normalized embeddings).
        """
        try:
            collections = self.client.get_collections().collections
            existing_names = {c.name for c in collections}

            if self._collection_name not in existing_names:
                self.client.create_collection(
                    collection_name=self._collection_name,
                    vectors_config=qdrant_models.VectorParams(
                        size=self.vector_size,
                        distance=qdrant_models.Distance.COSINE,
                    ),
                )
                # Create a payload index on doc_id for efficient filtering
                self.client.create_payload_index(
                    collection_name=self._collection_name,
                    field_name="doc_id",
                    field_schema=qdrant_models.PayloadSchemaType.KEYWORD,
                )
                logger.info(
                    "Created Qdrant collection '%s' with vector size %d",
                    self._collection_name,
                    self.vector_size,
                )
            else:
                logger.info(
                    "Qdrant collection '%s' already exists", self._collection_name
                )
        except Exception as e:
            logger.error("Failed to ensure collection exists: %s", e)
            raise

    # ------------------------------------------------------------------
    # Public API — matches the original VectorStoreManager interface
    # ------------------------------------------------------------------

    def create_index(self, doc_id: str, chunks: List[Document]) -> None:
        """
        Insert document chunks into the Qdrant collection.

        Each chunk is embedded using HuggingFaceEmbeddings and stored as a
        Qdrant point with payload containing doc_id, chunk_id, and text.

        Args:
            doc_id:  Unique identifier for the document.
            chunks:  List of LangChain Document objects (text chunks).

        Raises:
            ValueError: If the chunk list is empty.
            ConnectionError: If Qdrant is unreachable.
        """
        if not chunks:
            raise ValueError("Cannot create index from empty chunk list.")

        # Ensure the collection is ready
        self._ensure_collection()

        # 1. Extract texts from chunks
        texts = [chunk.page_content for chunk in chunks]

        # 2. Generate embeddings for all chunks
        logger.info("Generating embeddings for %d chunks (doc_id=%s)…", len(texts), doc_id)
        vectors = self.embeddings.embed_documents(texts)

        # 3. Build Qdrant points with deterministic UUIDs
        points: List[qdrant_models.PointStruct] = []
        for idx, (text, vector) in enumerate(zip(texts, vectors)):
            # Deterministic point ID derived from doc_id + chunk index
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}:{idx}"))

            points.append(
                qdrant_models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "doc_id": doc_id,
                        "chunk_id": idx,
                        "text": text,
                    },
                )
            )

        # 4. Batch upsert into Qdrant
        try:
            for batch_start in range(0, len(points), BATCH_SIZE):
                batch = points[batch_start : batch_start + BATCH_SIZE]
                self.client.upsert(
                    collection_name=self._collection_name,
                    points=batch,
                )
                logger.debug(
                    "Upserted batch %d–%d for doc_id=%s",
                    batch_start,
                    batch_start + len(batch) - 1,
                    doc_id,
                )
            logger.info(
                "Successfully indexed %d chunks for doc_id=%s", len(points), doc_id
            )
        except Exception as e:
            logger.error("Failed to upsert points for doc_id=%s: %s", doc_id, e)
            raise ConnectionError(
                f"Failed to store embeddings in Qdrant for doc_id={doc_id}: {e}"
            ) from e

    def similarity_search(
        self, doc_id: str, query: str, k: Optional[int] = None
    ) -> List[Document]:
        """
        Perform similarity search within a single document's chunks.

        Embeds the query, searches the Qdrant collection filtered by doc_id,
        and returns the top-k most relevant chunks as LangChain Documents.

        Args:
            doc_id:  Document identifier.
            query:   Search query string.
            k:       Number of top results to return (default from settings).

        Returns:
            List of most relevant Document chunks.

        Raises:
            FileNotFoundError: If no chunks exist for the given doc_id.
        """
        if k is None:
            k = settings.RETRIEVAL_TOP_K

        # Ensure the collection exists before searching
        self._ensure_collection()

        # 1. Embed the query
        query_vector = self.embeddings.embed_query(query)

        # 2. Search Qdrant with doc_id filter
        try:
            results = self.client.query_points(
                collection_name=self._collection_name,
                query=query_vector,
                query_filter=qdrant_models.Filter(
                    must=[
                        qdrant_models.FieldCondition(
                            key="doc_id",
                            match=qdrant_models.MatchValue(value=doc_id),
                        )
                    ]
                ),
                limit=k,
                with_payload=True,
            )
        except Exception as e:
            logger.error("Similarity search failed for doc_id=%s: %s", doc_id, e)
            raise ConnectionError(
                f"Qdrant search failed for doc_id={doc_id}: {e}"
            ) from e

        # 3. Check if any results were found
        if not results.points:
            raise FileNotFoundError(
                f"No indexed chunks found for document: {doc_id}"
            )

        # 4. Convert Qdrant results back to LangChain Document objects
        documents: List[Document] = []
        for point in results.points:
            text = point.payload.get("text", "")
            metadata = {
                "doc_id": point.payload.get("doc_id"),
                "chunk_id": point.payload.get("chunk_id"),
                "score": point.score,
            }
            documents.append(Document(page_content=text, metadata=metadata))

        return documents

    def delete_index(self, doc_id: str) -> bool:
        """
        Delete all indexed chunks for a document from Qdrant.

        Args:
            doc_id: Document identifier.

        Returns:
            True if points were deleted, False if none existed.
        """
        try:
            # Check if any points exist for this doc_id first
            if not self.index_exists(doc_id):
                logger.info("No points found for doc_id=%s, nothing to delete", doc_id)
                return False

            # Delete all points matching the doc_id filter
            self.client.delete(
                collection_name=self._collection_name,
                points_selector=qdrant_models.FilterSelector(
                    filter=qdrant_models.Filter(
                        must=[
                            qdrant_models.FieldCondition(
                                key="doc_id",
                                match=qdrant_models.MatchValue(value=doc_id),
                            )
                        ]
                    )
                ),
            )
            logger.info("Deleted all chunks for doc_id=%s", doc_id)
            return True
        except Exception as e:
            logger.error("Failed to delete index for doc_id=%s: %s", doc_id, e)
            raise ConnectionError(
                f"Failed to delete points from Qdrant for doc_id={doc_id}: {e}"
            ) from e

    def index_exists(self, doc_id: str) -> bool:
        """
        Check if any indexed chunks exist for the given document ID.

        Args:
            doc_id: Document identifier.

        Returns:
            True if at least one chunk exists, False otherwise.
        """
        try:
            # Ensure collection exists
            self._ensure_collection()

            # Scroll with doc_id filter, limit 1
            result = self.client.scroll(
                collection_name=self._collection_name,
                scroll_filter=qdrant_models.Filter(
                    must=[
                        qdrant_models.FieldCondition(
                            key="doc_id",
                            match=qdrant_models.MatchValue(value=doc_id),
                        )
                    ]
                ),
                limit=1,
            )
            points, _ = result
            return len(points) > 0
        except Exception as e:
            logger.warning("Could not check index existence for doc_id=%s: %s", doc_id, e)
            return False


# ---------------------------------------------------------------------------
# Singleton instance — same export name so all consumer files work unchanged
# ---------------------------------------------------------------------------
vector_store_manager = VectorDBManager()
