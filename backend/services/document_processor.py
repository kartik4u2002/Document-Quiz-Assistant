"""
Document processing service.
Handles text extraction, chunking, and FAISS indexing.
"""

import uuid
from typing import Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import settings
from backend.utils.loaders import load_document
from backend.db.vector_store import vector_store_manager


def process_document(filepath: str) -> Tuple[str, int]:
    """
    Process an uploaded document: extract text, chunk, embed, and store in FAISS.

    Args:
        filepath: Path to the uploaded document file.

    Returns:
        Tuple of (doc_id, num_chunks).

    Raises:
        ValueError: If the document is empty or unsupported.
    """
    # 1. Load document
    documents = load_document(filepath)

    if not documents:
        raise ValueError("Document is empty or could not be parsed.")

    # 2. Chunk the document
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text chunks could be generated from the document.")

    # 3. Generate unique document ID
    doc_id = str(uuid.uuid4())

    # 4. Create FAISS index
    vector_store_manager.create_index(doc_id, chunks)

    return doc_id, len(chunks)
