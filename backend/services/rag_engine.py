"""
RAG (Retrieval-Augmented Generation) engine.
Retrieves relevant chunks and uses IBM Granite LLM to answer questions.
"""

from backend.config import settings
from backend.db.vector_store import vector_store_manager
from backend.services.prompts import QA_PROMPT
from backend.services.llm import call_llm


def answer_question(doc_id: str, question: str) -> dict:
    """
    Answer a question using RAG: retrieve relevant chunks then generate answer.

    Args:
        doc_id: Document identifier.
        question: User's question about the document.

    Returns:
        Dict with question, answer, and source_chunks.
    """
    # 1. Retrieve relevant chunks
    relevant_chunks = vector_store_manager.similarity_search(
        doc_id, question, k=settings.RETRIEVAL_TOP_K
    )

    # 2. Build context from chunks
    context = "\n\n---\n\n".join(
        [chunk.page_content for chunk in relevant_chunks]
    )

    # 3. Format the prompt
    prompt = QA_PROMPT.format(context=context, question=question)

    # 4. Call the LLM
    answer_text = call_llm(prompt)

    return {
        "question": question,
        "answer": answer_text.strip(),
        "source_chunks": [chunk.page_content[:200] for chunk in relevant_chunks],
    }
