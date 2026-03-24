"""
Prompt templates for all LLM interactions.
Modular, clear, and designed to minimize hallucinations.
"""

# --------------------------------------------------------------------------- #
# Summarization Prompt
# --------------------------------------------------------------------------- #

SUMMARIZATION_PROMPT = """You are a helpful assistant that summarizes documents accurately.

Based ONLY on the following document content, provide a clear, concise, and well-structured summary.
Do NOT add any information that is not present in the provided content.

--- DOCUMENT CONTENT ---
{context}
--- END CONTENT ---

Provide a comprehensive summary covering the main points, key findings, and important details.
Write the summary in well-organized paragraphs. Keep it concise but informative.

Summary:"""


# --------------------------------------------------------------------------- #
# Quiz Generation Prompt
# --------------------------------------------------------------------------- #

QUIZ_GENERATION_PROMPT = """You are a quiz generator. Create exactly {num_questions} multiple-choice questions based ONLY on the provided document content.

Difficulty level: {difficulty}

--- DOCUMENT CONTENT ---
{context}
--- END CONTENT ---

Rules:
1. Each question MUST be answerable from the provided content only.
2. Each question must have exactly 4 options labeled A, B, C, D.
3. Exactly one option must be correct.
4. For "easy" difficulty: straightforward factual recall questions.
5. For "medium" difficulty: questions requiring understanding of concepts.
6. For "hard" difficulty: questions requiring analysis, inference, or connecting multiple ideas.

You MUST respond with ONLY valid JSON in this exact format, no other text:
{{
  "questions": [
    {{
      "question": "Your question text here?",
      "options": ["A) option text", "B) option text", "C) option text", "D) option text"],
      "answer": "A"
    }}
  ]
}}

Generate exactly {num_questions} questions now:"""


# --------------------------------------------------------------------------- #
# Question Answering (RAG) Prompt
# --------------------------------------------------------------------------- #

QA_PROMPT = """You are a helpful document assistant. Answer the user's question based ONLY on the provided context from the document.

--- RELEVANT CONTEXT ---
{context}
--- END CONTEXT ---

User Question: {question}

Instructions:
1. Answer ONLY based on the provided context above.
2. If the context does not contain enough information to answer the question, say: "I cannot find enough information in the document to answer this question."
3. Do NOT make up or infer information that is not explicitly stated in the context.
4. Be concise and direct in your answer.

Answer:"""
