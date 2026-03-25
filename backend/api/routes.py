"""
FastAPI API routes for the Document Quiz Assistant.
Endpoints: /upload, /status/{doc_id}, /summarize, /quiz, /ask
"""

import os
import uuid
import asyncio
import logging
from typing import Optional

from fastapi import APIRouter, File, UploadFile, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field

from backend.config import settings
from backend.services.document_processor import process_document
from backend.services.task_tracker import task_tracker
from backend.services.summarizer import summarize_document
from backend.services.quiz_engine import generate_quiz
from backend.services.rag_engine import answer_question

router = APIRouter()
logger = logging.getLogger(__name__)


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
    status: str


class StatusResponse(BaseModel):
    doc_id: str
    status: str
    filename: Optional[str] = None
    num_chunks: Optional[int] = None
    error: Optional[str] = None
    stage_timings: Optional[dict] = None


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
# Helpers
# --------------------------------------------------------------------------- #

def _check_doc_ready(doc_id: str) -> None:
    """
    Guard for consumer endpoints (/ask, /quiz, /summarize).
    Raises HTTPException if the document is not yet ready for querying.
    """
    status_info = task_tracker.get_status(doc_id)

    if status_info is None:
        # Not tracked — might be a legacy doc or unknown ID.
        # Let downstream FileNotFoundError handle it.
        return

    status = status_info["status"]

    if status in ("uploaded", "processing"):
        raise HTTPException(
            status_code=409,
            detail=(
                f"Document {doc_id} is still being processed "
                f"(status: {status}). Please wait and try again."
            ),
        )

    if status == "failed":
        raise HTTPException(
            status_code=422,
            detail=(
                f"Document {doc_id} processing failed: "
                f"{status_info.get('error', 'Unknown error')}. "
                f"Please re-upload the document."
            ),
        )


async def _run_processing_in_background(doc_id: str, filepath: str) -> None:
    """
    Background task: run document processing in a worker thread
    so we don't block the FastAPI event loop.
    """
    task_tracker.set_status(doc_id, "processing")

    try:
        # Run the CPU-heavy processing in a separate thread
        num_chunks, stage_timings = await asyncio.to_thread(
            process_document, filepath, doc_id
        )
        task_tracker.set_status(
            doc_id,
            "completed",
            num_chunks=num_chunks,
            stage_timings=stage_timings,
        )
        logger.info("doc_id=%s processing completed (%d chunks)", doc_id, num_chunks)

    except Exception as e:
        error_msg = str(e)
        task_tracker.set_status(doc_id, "failed", error=error_msg)
        logger.error("doc_id=%s processing failed: %s", doc_id, error_msg)


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #

@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """
    Upload a document (PDF, DOCX, or TXT) for processing.

    Returns immediately with a doc_id. Document processing (text extraction,
    chunking, embedding, Qdrant insertion) runs in the background.
    Poll GET /status/{doc_id} to check progress.
    """
    # 1. Validate file type
    allowed_extensions = {".pdf", ".docx", ".txt"}
    filename = file.filename or "unknown"
    ext = os.path.splitext(filename)[1].lower()

    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {', '.join(allowed_extensions)}"
        )

    # 2. Generate doc_id upfront so we can return it immediately
    doc_id = str(uuid.uuid4())

    # 3. Save uploaded file to disk
    upload_dir = settings.UPLOAD_DIR
    os.makedirs(upload_dir, exist_ok=True)
    filepath = os.path.join(upload_dir, f"{doc_id}_{filename}")

    try:
        with open(filepath, "wb") as f:
            content = await file.read()
            f.write(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")

    # 4. Register in task tracker
    task_tracker.create(doc_id, filename)

    # 5. Launch background processing (non-blocking)
    background_tasks.add_task(_run_processing_in_background, doc_id, filepath)

    logger.info("doc_id=%s | file saved, background processing started", doc_id)

    # 6. Return immediately
    return UploadResponse(
        doc_id=doc_id,
        filename=filename,
        status="uploaded",
    )


@router.get("/status/{doc_id}", response_model=StatusResponse)
async def get_processing_status(doc_id: str):
    """
    Get the processing status of an uploaded document.

    Status lifecycle: uploaded → processing → completed | failed
    """
    status_info = task_tracker.get_status(doc_id)

    if status_info is None:
        raise HTTPException(
            status_code=404,
            detail=f"No document found with ID: {doc_id}",
        )

    return StatusResponse(
        doc_id=doc_id,
        status=status_info["status"],
        filename=status_info.get("filename"),
        num_chunks=status_info.get("num_chunks"),
        error=status_info.get("error"),
        stage_timings=status_info.get("stage_timings"),
    )


@router.post("/summarize", response_model=SummarizeResponse)
async def summarize(request: SummarizeRequest):
    """Generate a summary of a previously uploaded document."""
    _check_doc_ready(request.doc_id)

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
    _check_doc_ready(request.doc_id)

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

    _check_doc_ready(request.doc_id)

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
