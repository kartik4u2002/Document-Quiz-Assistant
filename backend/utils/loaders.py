"""
Document loaders for PDF, DOCX, and TXT files.
Uses LangChain document loaders for consistent interface.
"""

from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_core.documents import Document


def load_document(filepath: str) -> List[Document]:
    """
    Load a document and return a list of LangChain Document objects.

    Args:
        filepath: Path to the document file.

    Returns:
        List of Document objects with page_content and metadata.

    Raises:
        ValueError: If the file type is not supported.
        FileNotFoundError: If the file does not exist.
    """
    path = Path(filepath)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    suffix = path.suffix.lower()

    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
    elif suffix == ".docx":
        loader = Docx2txtLoader(str(path))
    elif suffix == ".txt":
        loader = TextLoader(str(path), encoding="utf-8")
    else:
        raise ValueError(
            f"Unsupported file type: {suffix}. Supported types: .pdf, .docx, .txt"
        )

    documents = loader.load()
    return documents
