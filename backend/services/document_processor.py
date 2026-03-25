"""
Document processing service.
Handles text extraction, chunking, and vector DB indexing.
Accepts a pre-generated doc_id so it can be called from a background task.
"""

import time
import logging
from typing import Dict, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import settings
from backend.utils.loaders import load_document
from backend.db.vector_store import vector_store_manager

logger = logging.getLogger(__name__)


def process_document(filepath: str, doc_id: str) -> Tuple[int, Dict[str, float]]:
    """
    Process an uploaded document: extract text, chunk, embed, and store in Qdrant.

    Args:
        filepath: Path to the uploaded document file.
        doc_id:   Pre-generated unique document identifier.

    Returns:
        Tuple of (num_chunks, stage_timings).
        stage_timings is a dict mapping stage name → elapsed seconds.

    Raises:
        ValueError: If the document is empty or unsupported.
    """
    stage_timings: Dict[str, float] = {}

    # 1. Load document
    t0 = time.perf_counter()
    documents = load_document(filepath)
    stage_timings["load"] = round(time.perf_counter() - t0, 3)
    logger.info(
        "doc_id=%s | load: %.3fs | pages=%d",
        doc_id, stage_timings["load"], len(documents),
    )

    if not documents:
        raise ValueError("Document is empty or could not be parsed.")

    # 2. Chunk the document
    t0 = time.perf_counter()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    stage_timings["chunk"] = round(time.perf_counter() - t0, 3)
    logger.info(
        "doc_id=%s | chunk: %.3fs | chunks=%d",
        doc_id, stage_timings["chunk"], len(chunks),
    )

    if not chunks:
        raise ValueError("No text chunks could be generated from the document.")

    # 3. Embed + insert into Qdrant (batched inside VectorDBManager)
    t0 = time.perf_counter()
    vector_store_manager.create_index(doc_id, chunks)
    stage_timings["embed_and_upsert"] = round(time.perf_counter() - t0, 3)
    logger.info(
        "doc_id=%s | embed+upsert: %.3fs | chunks=%d",
        doc_id, stage_timings["embed_and_upsert"], len(chunks),
    )

    total = sum(stage_timings.values())
    logger.info("doc_id=%s | TOTAL: %.3fs", doc_id, total)

    return len(chunks), stage_timings
