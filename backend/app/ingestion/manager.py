"""Thread-safe PDF document ingestion, registry, and atomic FAISS/BM25 updates."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.core.config import (
    CHUNKS_FILE,
    INDEX_FILE,
    METADATA_FILE,
    PROCESSED_DATA_DIR,
    UPLOAD_DIR,
    get_max_upload_bytes,
)
from app.ingestion.chunker import chunk_text
from app.ingestion.parser import extract_pdf

DOCUMENTS_FILE = PROCESSED_DATA_DIR / "documents.json"
ALLOWED_MIME_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
    "",
}


class DocumentError(Exception):
    """Structured error carrying an appropriate HTTP status code."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def sanitize_filename(raw_name: str | None) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    if not raw_name:
        return ""
    base = Path(raw_name.replace("\\", "/")).name.strip()
    cleaned = re.sub(r"[^A-Za-z0-9._ -]+", "_", base)
    cleaned = cleaned.strip(" .")
    return cleaned[:150]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def _atomic_write_faiss(path: Path, index: faiss.Index) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    faiss.write_index(index, str(tmp_path))
    os.replace(tmp_path, path)


class DocumentManager:
    """Manages uploaded PDFs, document registry, and atomic index updates."""

    def __init__(
        self,
        hybrid_retriever,
        *,
        upload_dir: Path = UPLOAD_DIR,
        processed_dir: Path = PROCESSED_DATA_DIR,
        index_file: Path = INDEX_FILE,
        metadata_file: Path = METADATA_FILE,
        chunks_file: Path = CHUNKS_FILE,
        documents_file: Path = DOCUMENTS_FILE,
    ):
        self.hybrid_retriever = hybrid_retriever
        self.upload_dir = Path(upload_dir)
        self.processed_dir = Path(processed_dir)
        self.index_file = Path(index_file)
        self.metadata_file = Path(metadata_file)
        self.chunks_file = Path(chunks_file)
        self.documents_file = Path(documents_file)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._documents: list[dict[str, Any]] = []
        self._load_or_bootstrap_registry()

    def _load_or_bootstrap_registry(self) -> None:
        with self._lock:
            if self.documents_file.exists():
                try:
                    loaded = json.loads(
                        self.documents_file.read_text(encoding="utf-8")
                    )
                    if isinstance(loaded, list):
                        self._documents = loaded
                        return
                except (OSError, json.JSONDecodeError):
                    pass

            # Bootstrap registry read-only from existing metadata without rewriting index.
            grouped: dict[str, dict[str, Any]] = {}
            for chunk in getattr(self.hybrid_retriever, "documents", []):
                source = chunk.get("source") or "unknown.pdf"
                entry = grouped.get(source)
                if entry is None:
                    pdf_path = self.upload_dir / Path(str(source)).name
                    sha256 = (
                        _sha256_bytes(pdf_path.read_bytes())
                        if pdf_path.exists() and pdf_path.is_file()
                        else None
                    )
                    doc_id = chunk.get("document_id") or (
                        f"doc_{hashlib.sha256(str(source).encode('utf-8')).hexdigest()[:12]}"
                    )
                    entry = {
                        "document_id": doc_id,
                        "filename": str(source),
                        "sha256": sha256,
                        "chunk_count": 0,
                        "pages": set(),
                        "status": "indexed",
                        "uploaded_at": datetime.now(timezone.utc).isoformat(),
                    }
                    grouped[source] = entry
                entry["chunk_count"] += 1
                if chunk.get("page") is not None:
                    entry["pages"].add(chunk.get("page"))

            self._documents = [
                {
                    "document_id": entry["document_id"],
                    "filename": entry["filename"],
                    "sha256": entry["sha256"],
                    "chunk_count": entry["chunk_count"],
                    "page_count": len(entry["pages"]),
                    "status": entry["status"],
                    "uploaded_at": entry["uploaded_at"],
                }
                for entry in grouped.values()
            ]
            if self._documents:
                _atomic_write_json(self.documents_file, self._documents)

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(doc) for doc in self._documents]

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self._lock:
            for doc in self._documents:
                if doc.get("document_id") == document_id:
                    return dict(doc)
            return None

    def _rebuild_and_persist_index(
        self,
        new_metadata: list[dict[str, Any]],
        new_documents: list[dict[str, Any]],
    ) -> None:
        vector_store = self.hybrid_retriever.vector_store
        if not new_metadata:
            raise DocumentError("Cannot leave the vector index empty.", 400)

        texts = [chunk["text"] for chunk in new_metadata]
        embeddings = vector_store.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(new_metadata):
            raise DocumentError("Embedding generation returned unexpected shape.", 500)

        new_index = faiss.IndexFlatIP(embeddings.shape[1])
        new_index.add(embeddings)

        # Persist atomically via sibling temp files + os.replace.
        _atomic_write_faiss(self.index_file, new_index)
        _atomic_write_json(self.metadata_file, new_metadata)
        _atomic_write_json(self.chunks_file, new_metadata)
        _atomic_write_json(self.documents_file, new_documents)

        vector_store.index = new_index
        vector_store.metadata = new_metadata
        self.hybrid_retriever.set_corpus(new_metadata)
        self._documents = new_documents

    def upload_pdf(
        self,
        filename: str | None,
        content_type: str | None,
        data: bytes,
    ) -> dict[str, Any]:
        safe_name = sanitize_filename(filename)
        if not safe_name or not safe_name.lower().endswith(".pdf"):
            raise DocumentError("Only .pdf files are supported.", 400)

        mime = (content_type or "").split(";", 1)[0].strip().lower()
        if mime not in ALLOWED_MIME_TYPES:
            raise DocumentError(
                f"Unsupported content type '{mime}'. Upload a valid PDF file.", 400
            )

        if not data:
            raise DocumentError("Uploaded file is empty.", 400)

        max_bytes = get_max_upload_bytes()
        if len(data) > max_bytes:
            raise DocumentError(
                f"File exceeds the maximum allowed size ({max_bytes // (1024 * 1024)} MB).",
                413,
            )

        if b"%PDF-" not in data[:1024]:
            raise DocumentError(
                "Invalid PDF file signature. Please upload a valid PDF document.",
                400,
            )

        sha256 = _sha256_bytes(data)

        with self._lock:
            for existing in self._documents:
                if existing.get("sha256") == sha256:
                    raise DocumentError(
                        f"Duplicate document: '{existing.get('filename')}' is already indexed.",
                        409,
                    )

            document_id = f"doc_{uuid.uuid4().hex[:12]}"
            stored_path = self.upload_dir / f"{document_id}_{safe_name}"
            if stored_path.resolve().parent != self.upload_dir.resolve():
                raise DocumentError("Invalid upload filename.", 400)

            try:
                stored_path.write_bytes(data)
                pages = extract_pdf(str(stored_path))
                if not pages:
                    raise DocumentError(
                        "No readable text was found in the uploaded PDF.", 400
                    )

                raw_chunks = chunk_text(pages)
                if not raw_chunks:
                    raise DocumentError(
                        "PDF produced no indexable text chunks.", 400
                    )

                new_chunks = []
                for idx, chunk in enumerate(raw_chunks):
                    new_chunks.append(
                        {
                            **chunk,
                            "source": safe_name,
                            "document_id": document_id,
                            "chunk_id": f"{document_id}_chunk_{idx}",
                        }
                    )

                doc_record = {
                    "document_id": document_id,
                    "filename": safe_name,
                    "sha256": sha256,
                    "chunk_count": len(new_chunks),
                    "page_count": len({p.get("page") for p in pages}),
                    "status": "indexed",
                    "uploaded_at": datetime.now(timezone.utc).isoformat(),
                }

                combined_metadata = list(self.hybrid_retriever.documents) + new_chunks
                updated_documents = list(self._documents) + [doc_record]
                self._rebuild_and_persist_index(combined_metadata, updated_documents)
                return dict(doc_record)

            except DocumentError:
                if stored_path.exists():
                    stored_path.unlink(missing_ok=True)
                raise
            except Exception as exc:
                if stored_path.exists():
                    stored_path.unlink(missing_ok=True)
                raise DocumentError(
                    f"Failed to parse or index PDF ({type(exc).__name__}).", 400
                ) from exc

    def delete_document(self, document_id: str) -> dict[str, Any]:
        with self._lock:
            target = None
            for doc in self._documents:
                if doc.get("document_id") == document_id:
                    target = doc
                    break

            if target is None:
                raise DocumentError("Document not found.", 404)

            if len(self._documents) <= 1:
                raise DocumentError(
                    "Cannot delete the last remaining indexed document.", 400
                )

            target_name = target.get("filename")
            remaining_chunks = [
                chunk
                for chunk in self.hybrid_retriever.documents
                if chunk.get("document_id") != document_id
                and not (
                    chunk.get("document_id") is None
                    and chunk.get("source") == target_name
                )
            ]
            remaining_docs = [
                doc for doc in self._documents if doc.get("document_id") != document_id
            ]

            self._rebuild_and_persist_index(remaining_chunks, remaining_docs)

            # Remove stored uploaded file safely if present.
            for candidate in self.upload_dir.glob(f"{document_id}_*"):
                if candidate.resolve().parent == self.upload_dir.resolve():
                    candidate.unlink(missing_ok=True)

            return {"deleted": True, "document_id": document_id, "filename": target_name}
