# 📚 Document Quiz Assistant

An AI-powered application that lets you upload documents and interact with them through summarization, quiz generation, and question answering — all powered by **IBM Granite LLM** and **RAG (Retrieval-Augmented Generation)**.

## 🏗️ Architecture

```
Streamlit UI  →  FastAPI Backend  →  LangChain Services  →  FAISS + IBM Granite
```

- **Frontend**: Streamlit (interactive UI with tabs for Summary, Quiz, Q&A)
- **Backend**: FastAPI (REST API with 4 endpoints)
- **LLM**: IBM Granite 3.1 8B Instruct (via HuggingFace Inference API)
- **Vector Store**: FAISS (per-document isolated indexes)
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **Orchestration**: LangChain

## 📁 Project Structure

```
AI_Document_Quiz_App/
├── backend/
│   ├── main.py                     # FastAPI entrypoint
│   ├── config.py                   # Settings & env loading
│   ├── api/
│   │   └── routes.py               # API endpoints
│   ├── services/
│   │   ├── llm.py                  # IBM Granite LLM factory
│   │   ├── prompts.py              # Prompt templates
│   │   ├── document_processor.py   # Text extraction & chunking
│   │   ├── rag_engine.py           # RAG question answering
│   │   ├── quiz_engine.py          # MCQ quiz generation
│   │   └── summarizer.py           # Document summarization
│   ├── db/
│   │   └── vector_store.py         # FAISS vector store manager
│   └── utils/
│       └── loaders.py              # Document loaders (PDF/DOCX/TXT)
├── frontend/
│   └── streamlit_app.py            # Streamlit UI
├── data/faiss_indexes/             # Per-document FAISS indexes (auto-created)
├── uploads/                        # Uploaded files (auto-created)
├── requirements.txt
├── .env.example
└── README.md
```

## 🚀 Setup Instructions

### 1. Prerequisites

- Python 3.9 or higher
- A free [HuggingFace account](https://huggingface.co/join) and API token

### 2. Clone & Install

```bash
cd d:\AI_Document_Quiz_App

# Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Environment

```bash
# Copy the example env file
copy .env.example .env

# Edit .env and add your HuggingFace API token
# HF_API_TOKEN=hf_your_actual_token_here
```

### 4. Start the Backend

```bash
cd d:\AI_Document_Quiz_App
uvicorn backend.main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`. API docs at `http://localhost:8000/docs`.

### 5. Start the Frontend

Open a new terminal:

```bash
cd d:\AI_Document_Quiz_App
streamlit run frontend/streamlit_app.py
```

The UI will open at `http://localhost:8501`.

## 🔌 API Endpoints

### POST `/api/upload`
Upload a document (multipart form data).

**Request:**
```bash
curl -X POST http://localhost:8000/api/upload \
  -F "file=@sample.pdf"
```

**Response:**
```json
{
  "doc_id": "a1b2c3d4-...",
  "filename": "sample.pdf",
  "num_chunks": 42,
  "status": "processed"
}
```

### POST `/api/summarize`
Generate a summary of a processed document.

**Request:**
```json
{ "doc_id": "a1b2c3d4-..." }
```

**Response:**
```json
{
  "doc_id": "a1b2c3d4-...",
  "summary": "This document discusses..."
}
```

### POST `/api/quiz`
Generate MCQ quiz questions.

**Request:**
```json
{
  "doc_id": "a1b2c3d4-...",
  "num_questions": 5,
  "difficulty": "medium"
}
```

**Response:**
```json
{
  "doc_id": "a1b2c3d4-...",
  "difficulty": "medium",
  "questions": [
    {
      "question": "What is the main topic?",
      "options": ["A) Topic 1", "B) Topic 2", "C) Topic 3", "D) Topic 4"],
      "answer": "A"
    }
  ]
}
```

### POST `/api/ask`
Ask a question about the document (RAG-based).

**Request:**
```json
{
  "doc_id": "a1b2c3d4-...",
  "question": "What are the key findings?"
}
```

**Response:**
```json
{
  "doc_id": "a1b2c3d4-...",
  "question": "What are the key findings?",
  "answer": "The key findings include...",
  "source_chunks": ["chunk text 1...", "chunk text 2..."]
}
```

## ⚙️ Configuration

Environment variables (set in `.env`):

| Variable | Default | Description |
|---|---|---|
| `HF_API_TOKEN` | (required) | HuggingFace API token |
| `GRANITE_MODEL_ID` | `ibm-granite/granite-3.1-8b-instruct` | IBM Granite model |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |

## 🧠 How RAG Works in This App

1. **Upload**: Document text is extracted, split into 500-char chunks (100 overlap), embedded, and stored in a per-document FAISS index.
2. **Query**: User's question is embedded and matched against the FAISS index to find the top-5 most relevant chunks.
3. **Generate**: The relevant chunks + question are sent to IBM Granite, which generates an answer grounded in the document content.

## 📝 License

This project is for educational and demonstration purposes.
