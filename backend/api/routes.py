"""
FastAPI API routes for the Document Quiz Assistant.
Endpoints: /upload, /summarize, /quiz, /ask
"""

import os
import shutil
import asyncio
from typing import Optional

from fastapi import APIRouter, File, UploadFile, HTTPException
from pydantic import BaseModel, Field

from backend.config import settings
from backend.services.document_processor import process_document
from backend.services.summarizer import summarize_document
from backend.services.quiz_engine import generate_quiz
from backend.services.rag_engine import answer_question

router = APIRouter()


# --------------------------------------------------------------------------- #
# Request / Response Models
# --------------------------------------------------------------------------- #

class SummarizeRequest(BaseModel):
    doc_id: str


class QuizRequest(BaseModel):
    doc_id: str
    num_questions: int = Field(default=5, ge=1, le=20)
    difficulty: str = Field(default="medium", pattern="^(easy|medium|hard)$")


class AskRequest(BaseModel):
    doc_id: str
    question: str


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    num_chunks: int
    status: str


class SummarizeResponse(BaseModel):
    doc_id: str
    summary: str


class QuizResponse(BaseModel):
    doc_id: str
    difficulty: str
    questions: list


class AskResponse(BaseModel):
    doc_id: str
    question: str
    answer: str
    source_chunks: list


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #

@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a document (PDF, DOCX, or TXT) for processing.
    Extracts text, chunks it, and creates a FAISS vector index.
    """
    # Validate file type
    allowed_extensions = {".pdf", ".docx", ".txt"}
    filename = file.filename or "unknown"
    ext = os.path.splitext(filename)[1].lower()

    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {', '.join(allowed_extensions)}"
        )

    # Save uploaded file
    upload_dir = settings.UPLOAD_DIR
    os.makedirs(upload_dir, exist_ok=True)
    filepath = os.path.join(upload_dir, filename)

    try:
        with open(filepath, "wb") as f:
            content = await file.read()
            f.write(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")

    # Process document (run in thread to avoid blocking the async event loop)
    try:
        doc_id, num_chunks = await asyncio.to_thread(process_document, filepath)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

    return UploadResponse(
        doc_id=doc_id,
        filename=filename,
        num_chunks=num_chunks,
        status="processed"
    )


@router.post("/summarize", response_model=SummarizeResponse)
async def summarize(request: SummarizeRequest):
    """Generate a summary of a previously uploaded document."""
    try:
        summary = summarize_document(request.doc_id)
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"Document not found: {request.doc_id}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Summarization failed: {str(e)}")

    return SummarizeResponse(doc_id=request.doc_id, summary=summary)


@router.post("/quiz", response_model=QuizResponse)
async def quiz(request: QuizRequest):
    """Generate MCQ quiz questions from a previously uploaded document."""
    try:
        quiz_data = generate_quiz(
            doc_id=request.doc_id,
            num_questions=request.num_questions,
            difficulty=request.difficulty,
        )
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"Document not found: {request.doc_id}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Quiz generation failed: {str(e)}")

    return QuizResponse(
        doc_id=request.doc_id,
        difficulty=request.difficulty,
        questions=quiz_data.get("questions", []),
    )


@router.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    """Ask a question about a previously uploaded document (RAG-based)."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = answer_question(request.doc_id, request.question)
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"Document not found: {request.doc_id}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Question answering failed: {str(e)}")

    return AskResponse(
        doc_id=request.doc_id,
        question=result["question"],
        answer=result["answer"],
        source_chunks=result.get("source_chunks", []),
    )
