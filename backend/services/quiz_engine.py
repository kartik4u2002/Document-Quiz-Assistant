"""
Quiz generation engine.
Generates MCQ quizzes from document content using IBM Granite LLM.
"""

import json
import re
from typing import Optional

from backend.config import settings
from backend.db.vector_store import vector_store_manager
from backend.services.prompts import QUIZ_GENERATION_PROMPT
from backend.services.llm import call_llm


def _extract_json(text: str) -> dict:
    """Extract JSON from LLM response, handling potential extra text."""
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find JSON block in the response
    json_match = re.search(r'\{[\s\S]*\}', text)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass

    # If all else fails, return a fallback structure
    return {
        "questions": [
            {
                "question": "Could not parse quiz from LLM response. Please try again.",
                "options": ["A) N/A", "B) N/A", "C) N/A", "D) N/A"],
                "answer": "A",
            }
        ]
    }


def generate_quiz(
    doc_id: str,
    num_questions: int = 5,
    difficulty: str = "medium",
) -> dict:
    """
    Generate a quiz with MCQs from document content.

    Args:
        doc_id: Document identifier.
        num_questions: Number of questions to generate (default 5).
        difficulty: Difficulty level - "easy", "medium", or "hard".

    Returns:
        Dict with structured quiz questions in JSON format.
    """
    # Validate difficulty
    difficulty = difficulty.lower()
    if difficulty not in ("easy", "medium", "hard"):
        difficulty = "medium"

    # 1. Retrieve a broad set of chunks for quiz generation
    #    Use a generic query to get diverse content
    queries = [
        "main topics and key concepts",
        "important facts and details",
        "definitions and explanations",
    ]

    all_chunks = []
    seen_content = set()

    for query in queries:
        chunks = vector_store_manager.similarity_search(doc_id, query, k=4)
        for chunk in chunks:
            content_hash = hash(chunk.page_content)
            if content_hash not in seen_content:
                seen_content.add(content_hash)
                all_chunks.append(chunk)

    # 2. Build context
    context = "\n\n---\n\n".join(
        [chunk.page_content for chunk in all_chunks[:10]]
    )

    # 3. Format the prompt
    prompt = QUIZ_GENERATION_PROMPT.format(
        num_questions=num_questions,
        difficulty=difficulty,
        context=context,
    )

    # 4. Call the LLM
    response_text = call_llm(prompt)

    # 5. Parse JSON response
    quiz_data = _extract_json(response_text.strip())

    # 6. Validate structure
    if "questions" not in quiz_data:
        quiz_data = {"questions": []}

    for q in quiz_data["questions"]:
        if "question" not in q:
            q["question"] = "Error generating question"
        if "options" not in q or len(q["options"]) != 4:
            q["options"] = ["A) N/A", "B) N/A", "C) N/A", "D) N/A"]
        if "answer" not in q:
            q["answer"] = "A"

    return quiz_data
