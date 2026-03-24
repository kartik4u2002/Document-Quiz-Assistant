"""
FastAPI application entrypoint for the Document Quiz Assistant.
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create required directories on startup."""
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    os.makedirs(settings.FAISS_INDEX_DIR, exist_ok=True)
    print("✅ Document Quiz Assistant backend started.")
    print(f"   Upload dir : {settings.UPLOAD_DIR}")
    print(f"   FAISS dir  : {settings.FAISS_INDEX_DIR}")
    print(f"   LLM model  : {settings.GRANITE_MODEL_ID}")
    print(f"   Embed model: {settings.EMBEDDING_MODEL}")
    yield
    print("👋 Backend shutting down.")


app = FastAPI(
    title="Document Quiz Assistant",
    description=(
        "Upload documents and use AI to generate summaries, quizzes, "
        "and answer questions using RAG with IBM Granite."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware — allow Streamlit (default port 8501) and any local origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="/api")


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "running",
        "application": "Document Quiz Assistant",
        "version": "1.0.0",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host=settings.BACKEND_HOST,
        port=settings.BACKEND_PORT,
        reload=True,
        timeout_keep_alive=600,
    )
