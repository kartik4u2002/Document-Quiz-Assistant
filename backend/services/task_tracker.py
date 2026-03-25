"""
In-memory task/status tracker for document processing jobs.

Thread-safe status management for tracking async document processing
through its lifecycle: uploaded → processing → completed | failed.
"""

import threading
import time
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class TaskTracker:
    """
    Thread-safe, in-memory tracker for document processing status.

    Each document is tracked with:
        - status: "uploaded" | "processing" | "completed" | "failed"
        - filename: original filename
        - num_chunks: number of chunks (set after processing)
        - error: error message if failed
        - created_at: timestamp when tracking started
        - updated_at: timestamp of last status update
        - stage_timings: dict of stage_name → elapsed_seconds
    """

    def __init__(self):
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create(self, doc_id: str, filename: str) -> None:
        """Register a new document for tracking."""
        with self._lock:
            self._tasks[doc_id] = {
                "doc_id": doc_id,
                "status": "uploaded",
                "filename": filename,
                "num_chunks": None,
                "error": None,
                "created_at": time.time(),
                "updated_at": time.time(),
                "stage_timings": {},
            }
        logger.info("Tracking started for doc_id=%s (%s)", doc_id, filename)

    def set_status(
        self,
        doc_id: str,
        status: str,
        *,
        num_chunks: Optional[int] = None,
        error: Optional[str] = None,
        stage_timings: Optional[Dict[str, float]] = None,
    ) -> None:
        """Update the status and optional metadata for a document."""
        with self._lock:
            if doc_id not in self._tasks:
                logger.warning("set_status called for unknown doc_id=%s", doc_id)
                return
            task = self._tasks[doc_id]
            task["status"] = status
            task["updated_at"] = time.time()
            if num_chunks is not None:
                task["num_chunks"] = num_chunks
            if error is not None:
                task["error"] = error
            if stage_timings is not None:
                task["stage_timings"] = stage_timings
        logger.info("doc_id=%s → status=%s", doc_id, status)

    def get_status(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """
        Get the current status dict for a document.

        Returns:
            Status dict or None if doc_id is not tracked.
        """
        with self._lock:
            task = self._tasks.get(doc_id)
            return dict(task) if task else None


# ---------------------------------------------------------------------------
# Singleton instance
# ---------------------------------------------------------------------------
task_tracker = TaskTracker()
