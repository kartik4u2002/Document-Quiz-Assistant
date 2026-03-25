"""
Streamlit Frontend for the Document Quiz Assistant.
Provides UI for document upload, summarization, quiz generation, and Q&A.
"""

import time
import streamlit as st
import requests
import json

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

API_BASE_URL = "http://localhost:8000/api"
POLL_INTERVAL_SECONDS = 2

# --------------------------------------------------------------------------- #
# Page Config
# --------------------------------------------------------------------------- #

st.set_page_config(
    page_title="Document Quiz Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Custom CSS
# --------------------------------------------------------------------------- #

st.markdown("""
<style>
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        max-width: 1200px;
    }

    /* Header styling */
    .main-header {
        text-align: center;
        padding: 1rem 0 2rem 0;
    }

    .main-header h1 {
        color: #1E88E5;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }

    .main-header p {
        color: #666;
        font-size: 1.1rem;
    }

    /* Status badges */
    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 1rem;
        font-size: 0.85rem;
        font-weight: 600;
    }

    .status-success {
        background-color: #E8F5E9;
        color: #2E7D32;
    }

    .status-info {
        background-color: #E3F2FD;
        color: #1565C0;
    }

    /* Quiz styling */
    .quiz-question {
        background: linear-gradient(135deg, #f5f7fa 0%, #e4e8f0 100%);
        padding: 1.5rem;
        border-radius: 0.75rem;
        margin: 1rem 0;
        border-left: 4px solid #1E88E5;
        color: #222;
    }

    .quiz-question h4 {
        color: #1E88E5;
        margin-bottom: 0.75rem;
    }

    .quiz-question p {
        color: #333;
    }

    /* Chat message styling */
    .chat-answer {
        background: #f0f4ff;
        padding: 1rem 1.5rem;
        border-radius: 0.75rem;
        border-left: 4px solid #42A5F5;
        margin: 0.5rem 0;
        color: #222;
    }

    /* Summary box */
    .summary-box {
        background: linear-gradient(135deg, #f8fffe 0%, #e8f5e9 100%);
        padding: 1.5rem;
        border-radius: 0.75rem;
        border-left: 4px solid #4CAF50;
        color: #222;
        line-height: 1.7;
        font-size: 1rem;
    }

    /* Sidebar styling */
    .sidebar .sidebar-content {
        padding-top: 1rem;
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a237e 0%, #283593 100%);
    }

    div[data-testid="stSidebar"] .stMarkdown h2,
    div[data-testid="stSidebar"] .stMarkdown h3 {
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Session State Initialization
# --------------------------------------------------------------------------- #

if "doc_id" not in st.session_state:
    st.session_state.doc_id = None
if "filename" not in st.session_state:
    st.session_state.filename = None
if "num_chunks" not in st.session_state:
    st.session_state.num_chunks = 0
if "doc_status" not in st.session_state:
    st.session_state.doc_status = None
if "summary" not in st.session_state:
    st.session_state.summary = None
if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "user_answers" not in st.session_state:
    st.session_state.user_answers = {}


# --------------------------------------------------------------------------- #
# Helper Functions
# --------------------------------------------------------------------------- #

def upload_file(file):
    """Upload a file to the backend API (returns immediately)."""
    try:
        files = {"file": (file.name, file.getvalue(), file.type)}
        response = requests.post(f"{API_BASE_URL}/upload", files=files, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error("⚠️ Cannot connect to the backend. Make sure the FastAPI server is running on port 8000.")
        return None
    except requests.exceptions.HTTPError as e:
        st.error(f"⚠️ Upload failed: {e.response.json().get('detail', str(e))}")
        return None
    except Exception as e:
        st.error(f"⚠️ Upload failed: {str(e)}")
        return None


def poll_status(doc_id):
    """Poll the backend for document processing status."""
    try:
        response = requests.get(f"{API_BASE_URL}/status/{doc_id}", timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


def wait_for_processing(doc_id):
    """
    Poll the /status endpoint until processing completes or fails.
    Shows a spinner with status updates in the Streamlit UI.
    """
    status_placeholder = st.empty()
    progress_bar = st.progress(0, text="Starting processing...")

    while True:
        result = poll_status(doc_id)
        if result is None:
            status_placeholder.warning("⚠️ Could not reach backend for status update...")
            time.sleep(POLL_INTERVAL_SECONDS)
            continue

        status = result.get("status", "unknown")

        if status == "uploaded":
            progress_bar.progress(10, text="📄 File uploaded, queued for processing...")
        elif status == "processing":
            progress_bar.progress(50, text="⚙️ Processing document (extracting, chunking, embedding)...")
        elif status == "completed":
            num_chunks = result.get("num_chunks", 0)
            timings = result.get("stage_timings", {})
            progress_bar.progress(100, text="✅ Processing complete!")
            status_placeholder.empty()

            # Show timing details
            if timings:
                timing_parts = []
                if "load" in timings:
                    timing_parts.append(f"Load: {timings['load']:.1f}s")
                if "chunk" in timings:
                    timing_parts.append(f"Chunk: {timings['chunk']:.1f}s")
                if "embed_and_upsert" in timings:
                    timing_parts.append(f"Embed+Store: {timings['embed_and_upsert']:.1f}s")
                total = sum(timings.values())
                st.caption(f"⏱️ {' | '.join(timing_parts)} | Total: {total:.1f}s")

            return num_chunks
        elif status == "failed":
            error = result.get("error", "Unknown error")
            progress_bar.progress(100, text="❌ Processing failed!")
            status_placeholder.error(f"⚠️ Processing failed: {error}")
            return None

        time.sleep(POLL_INTERVAL_SECONDS)


def get_summary(doc_id):
    """Get document summary from the backend API."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/summarize",
            json={"doc_id": doc_id},
            timeout=300,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error("⚠️ Cannot connect to the backend.")
        return None
    except requests.exceptions.HTTPError as e:
        detail = e.response.json().get("detail", str(e))
        st.error(f"⚠️ Summarization failed: {detail}")
        return None
    except Exception as e:
        st.error(f"⚠️ Summarization failed: {str(e)}")
        return None


def get_quiz(doc_id, num_questions=5, difficulty="medium"):
    """Get quiz questions from the backend API."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/quiz",
            json={
                "doc_id": doc_id,
                "num_questions": num_questions,
                "difficulty": difficulty,
            },
            timeout=300,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error("⚠️ Cannot connect to the backend.")
        return None
    except requests.exceptions.HTTPError as e:
        detail = e.response.json().get("detail", str(e))
        st.error(f"⚠️ Quiz generation failed: {detail}")
        return None
    except Exception as e:
        st.error(f"⚠️ Quiz generation failed: {str(e)}")
        return None


def ask_question(doc_id, question):
    """Ask a question about the document via the backend API."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/ask",
            json={"doc_id": doc_id, "question": question},
            timeout=300,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error("⚠️ Cannot connect to the backend.")
        return None
    except requests.exceptions.HTTPError as e:
        detail = e.response.json().get("detail", str(e))
        st.error(f"⚠️ Question answering failed: {detail}")
        return None
    except Exception as e:
        st.error(f"⚠️ Question answering failed: {str(e)}")
        return None


# --------------------------------------------------------------------------- #
# Sidebar — Document Upload
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.markdown("## 📁 Document Upload")
    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Choose a document",
        type=["pdf", "docx", "txt"],
        help="Upload a PDF, DOCX, or TXT file to get started.",
    )

    if uploaded_file is not None:
        if st.button("🚀 Upload & Process", use_container_width=True, type="primary"):
            # Step 1: Upload (fast — returns immediately)
            with st.spinner("📤 Uploading file..."):
                result = upload_file(uploaded_file)

            if result:
                doc_id = result["doc_id"]
                st.session_state.doc_id = doc_id
                st.session_state.filename = result["filename"]
                st.session_state.doc_status = "uploaded"
                # Reset previous results
                st.session_state.summary = None
                st.session_state.quiz_data = None
                st.session_state.chat_history = []
                st.session_state.user_answers = {}

                st.success("📤 File uploaded! Processing in background...")

                # Step 2: Poll for processing completion
                num_chunks = wait_for_processing(doc_id)

                if num_chunks is not None:
                    st.session_state.num_chunks = num_chunks
                    st.session_state.doc_status = "completed"
                    st.success("✅ Document processed successfully!")
                else:
                    st.session_state.doc_status = "failed"

    st.markdown("---")

    # Document status
    if st.session_state.doc_id:
        st.markdown("### 📋 Document Info")
        st.markdown(f"**File:** {st.session_state.filename}")
        st.markdown(f"**Status:** {st.session_state.doc_status or 'unknown'}")
        if st.session_state.doc_status == "completed":
            st.markdown(f"**Chunks:** {st.session_state.num_chunks}")
        st.markdown(f"**ID:** `{st.session_state.doc_id[:8]}...`")
    else:
        st.info("No document uploaded yet.")


# --------------------------------------------------------------------------- #
# Main Content
# --------------------------------------------------------------------------- #

# Header
st.markdown("""
<div class="main-header">
    <h1>📚 Document Quiz Assistant</h1>
    <p>Upload a document and let AI summarize it, generate quizzes, and answer your questions.</p>
</div>
""", unsafe_allow_html=True)

if st.session_state.doc_id is None:
    # Welcome screen
    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 📝 Summarize")
        st.markdown("Get a concise, AI-generated summary of your document's key points.")

    with col2:
        st.markdown("### 🧠 Quiz")
        st.markdown("Generate MCQ quizzes at easy, medium, or hard difficulty levels.")

    with col3:
        st.markdown("### 💬 Q&A Chat")
        st.markdown("Ask questions and get accurate, context-based answers from your document.")

    st.markdown("---")
    st.markdown("##### 👈 Upload a document in the sidebar to get started!")

elif st.session_state.doc_status != "completed":
    st.warning("⏳ Document is not ready yet. Please wait for processing to complete.")

else:
    # Tabs for different features
    tab_summary, tab_quiz, tab_qa = st.tabs(["📝 Summary", "🧠 Quiz", "💬 Q&A Chat"])

    # ------------------------------------------------------------------- #
    # Tab 1: Summary
    # ------------------------------------------------------------------- #
    with tab_summary:
        st.markdown("### Document Summary")

        if st.button("✨ Generate Summary", key="btn_summary", type="primary"):
            with st.spinner("🤖 Generating summary..."):
                result = get_summary(st.session_state.doc_id)
            if result:
                st.session_state.summary = result["summary"]

        if st.session_state.summary:
            st.markdown(f"""
            <div class="summary-box">
                {st.session_state.summary}
            </div>
            """, unsafe_allow_html=True)

    # ------------------------------------------------------------------- #
    # Tab 2: Quiz
    # ------------------------------------------------------------------- #
    with tab_quiz:
        st.markdown("### Quiz Generator")

        col_diff, col_num = st.columns(2)
        with col_diff:
            difficulty = st.selectbox(
                "Difficulty Level",
                ["easy", "medium", "hard"],
                index=1,
                help="Choose the difficulty level for quiz questions.",
            )
        with col_num:
            num_questions = st.slider(
                "Number of Questions",
                min_value=1,
                max_value=15,
                value=5,
                help="How many questions to generate.",
            )

        if st.button("🎯 Generate Quiz", key="btn_quiz", type="primary"):
            with st.spinner("🤖 Generating quiz questions..."):
                result = get_quiz(st.session_state.doc_id, num_questions, difficulty)
            if result:
                st.session_state.quiz_data = result
                st.session_state.user_answers = {}

        if st.session_state.quiz_data and st.session_state.quiz_data.get("questions"):
            questions = st.session_state.quiz_data["questions"]

            st.markdown(f"""
            <span class="status-badge status-info">
                {len(questions)} Questions • {st.session_state.quiz_data.get('difficulty', 'medium').title()} Difficulty
            </span>
            """, unsafe_allow_html=True)

            st.markdown("")

            for i, q in enumerate(questions):
                st.markdown(f"""
                <div class="quiz-question">
                    <h4>Question {i + 1}</h4>
                    <p>{q.get('question', 'N/A')}</p>
                </div>
                """, unsafe_allow_html=True)

                options = q.get("options", [])
                correct_answer = q.get("answer", "A")

                selected = st.radio(
                    f"Select your answer for Q{i + 1}:",
                    options=options,
                    key=f"q_{i}",
                    label_visibility="collapsed",
                )

                st.session_state.user_answers[i] = selected

                # Check answer button
                if st.button(f"Check Answer", key=f"check_{i}"):
                    if selected and correct_answer in selected:
                        st.success(f"✅ Correct! The answer is {correct_answer}.")
                    else:
                        st.error(f"❌ Wrong! The correct answer is **{correct_answer}**.")

                st.markdown("---")

    # ------------------------------------------------------------------- #
    # Tab 3: Q&A Chat
    # ------------------------------------------------------------------- #
    with tab_qa:
        st.markdown("### Ask Questions About Your Document")

        # Display chat history
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                with st.chat_message("user"):
                    st.markdown(msg["content"])
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(f"""
                    <div class="chat-answer">
                        {msg["content"]}
                    </div>
                    """, unsafe_allow_html=True)

        # Chat input
        user_question = st.chat_input(
            "Ask a question about your document...",
            key="qa_input",
        )

        if user_question:
            # Add user message
            st.session_state.chat_history.append(
                {"role": "user", "content": user_question}
            )
            with st.chat_message("user"):
                st.markdown(user_question)

            # Get answer
            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("🔍 Searching document..."):
                    result = ask_question(st.session_state.doc_id, user_question)

                if result:
                    answer = result["answer"]
                    st.markdown(f"""
                    <div class="chat-answer">
                        {answer}
                    </div>
                    """, unsafe_allow_html=True)

                    # Show source chunks in expander
                    with st.expander("📄 View Source Chunks"):
                        for j, chunk in enumerate(result.get("source_chunks", [])):
                            st.markdown(f"**Chunk {j + 1}:**")
                            st.text(chunk)
                            st.markdown("---")

                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": answer}
                    )
                else:
                    error_msg = "Sorry, I couldn't process your question. Please try again."
                    st.markdown(error_msg)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": error_msg}
                    )


# --------------------------------------------------------------------------- #
# Footer
# --------------------------------------------------------------------------- #
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #888; font-size: 0.85rem;'>"
    "Document Quiz Assistant • Powered by AI & LangChain"
    "</div>",
    unsafe_allow_html=True,
)
