"""
Document summarization service.
Generates concise summaries from document content using IBM Granite LLM.
"""

from backend.config import settings
from backend.db.vector_store import vector_store_manager
from backend.services.prompts import SUMMARIZATION_PROMPT
from backend.services.llm import call_llm


def summarize_document(doc_id: str) -> str:
    """
    Generate a concise summary of a document using its indexed chunks.

    Args:
        doc_id: Document identifier.

    Returns:
        Summary text string.
    """
    # Retrieve a broad set of chunks covering the document
    queries = [
        "overview and main purpose",
        "key findings and conclusions",
        "important details and facts",
    ]

    all_chunks = []
    seen_content = set()

    for query in queries:
        chunks = vector_store_manager.similarity_search(doc_id, query, k=5)
        for chunk in chunks:
            content_hash = hash(chunk.page_content)
            if content_hash not in seen_content:
                seen_content.add(content_hash)
                all_chunks.append(chunk)

    # Build context from all unique chunks
    context = "\n\n---\n\n".join(
        [chunk.page_content for chunk in all_chunks[:12]]
    )

    # Format prompt and call LLM
    prompt = SUMMARIZATION_PROMPT.format(context=context)
    summary = call_llm(prompt)

    return summary.strip()
