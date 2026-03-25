"""
Application configuration loaded from environment variables.
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load .env file from project root
_project_root = Path(__file__).resolve().parent.parent
load_dotenv(_project_root / ".env")


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # --- HuggingFace / LLM ---
    # HF_API_TOKEN: str = "your_huggingface_api_token_here"
    HF_API_TOKEN: str 
    GRANITE_MODEL_ID: str = "Qwen/Qwen2.5-Coder-32B-Instruct"

    # --- Embeddings ---
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Paths ---
    UPLOAD_DIR: str = str(_project_root / "uploads")

    # --- Qdrant Vector Database ---
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION_NAME: str = "document_chunks"

    # --- RAG ---
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 100
    RETRIEVAL_TOP_K: int = 5

    # --- Server ---
    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = 8000

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
